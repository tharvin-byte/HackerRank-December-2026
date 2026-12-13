"""Stage 4A: LLM structured rule extraction & targeted active vision verification.

Design boundary:
- The LLM NEVER decides allocations.
- It extracts structured constraints from `question` and active `ad_limits.reason`
  into a validated Pydantic schema (converted to schemas.ExtractedRules).
- When a visual/SKU/language/playback check on raw media is required or uncertain,
  it runs a targeted multimodal check on the actual .jpg/.mp4 files and adds any
  visually non-compliant (scope_id, ad_id) to ExtractedRules.disqualified_pairs.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from data_loader import CaseBundle
from llm_client import CallUsage, GeminiStructuredClient
from routing import RoutingDecision
from schemas import (
    AdContributionOverride,
    DiscreteBookingOption,
    DiscreteOptionLeg,
    ExtractedRules,
)


EXACT_BOILERPLATE_REASONS = {
    "placement approval for this variant and segment.",
    "current signed spend clearance for this placement.",
    "current approved ceiling for this delivery line.",
    "approved local backup capacity.",
    "signed placement clearance for the current rollout.",
    "the dealer on this route has no remaining eligible appointments.",
    "the creative names the other market's parlour.",
}

PURE_NUMERIC_CAP_PATTERNS = (
    re.compile(r"^[a-z0-9\s\-&']+ operations cleared up to \$\d+(?:\.\d+)? of additional spend for this placement and variant\.$", re.I),
    re.compile(r"^the available stock supports only \$\d+(?:\.\d+)? of additional spend for this version in the scope\.$", re.I),
    re.compile(r"^the dealer can support \$\d+(?:\.\d+)? of additional spend in this window\.$", re.I),
    re.compile(r"^updated operations approval for [^.]+\. availability is local and cannot be transferred\.$", re.I),
)

CAVEAT_KEYWORDS_RE = re.compile(
    r"\b(per arm|for each arm|setup|talent clearance|test slot|allow .* days|start date|"
    r"visibly|only approved|signed off|cannot be used|must show|body copy|language|"
    r"sku|colorway|contrasting|playback|window|contribution|indivisible|superseded)\b",
    re.I,
)

CONTRIBUTION_PAT = re.compile(
    r"Contribution is \$(\d+(?:\.\d+)?) per qualifying (?:order|unit)", re.I
)
QUESTION_PER_AD_CONTRIB_PAT = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*(?:per qualifying (?:unit|order)\s*)?for\s+(ad_\d+)", re.I
)
FULL_BLOCK_PAT = re.compile(
    r"full \$(\d+(?:\.\d+)?) booking|indivisible booking.*?: \$(\d+(?:\.\d+)?)", re.I
)


def parse_deterministic_rules(bundle: CaseBundle) -> Tuple[ExtractedRules, bool]:
    """Deterministically parse boilerplate limits and unambiguous numeric clauses.

    Returns (rules, needs_llm_rule_extraction).
    If ANY qualitative handoff, visual/language rule, discrete bundle, or unknown
    non-boilerplate ad_limit reason exists, returns needs_llm_rule_extraction=True.
    """
    req = bundle.request
    q = req.get("question", "") or ""
    rules = ExtractedRules()
    needs_llm = False

    # Check question-level reservation / floor / positive-net-value flags
    if re.search(r"full-budget alternatives|use at most one|indivisible booking", q, re.I):
        rules.mutually_exclusive_reservations = True
    if re.search(r"round(?:ing)? down", q, re.I):
        rules.floor_projected_outcomes = True
    if re.search(r"positive net value", q, re.I):
        rules.require_positive_net_value = True

    # Per-ad contribution stated directly in question (e.g. "$22 per qualifying unit for ad_09 and $25 for ad_11")
    for m in QUESTION_PER_AD_CONTRIB_PAT.finditer(q):
        val = float(m.group(1))
        aid = m.group(2)
        rules.contribution_overrides.append(
            AdContributionOverride(ad_id=aid, contribution_per_outcome_usd=val, source_id=req["case_id"])
        )

    # Check if question has discrete fixed booking options / bundles or complex qualitative conditions
    if re.search(
        r"fixed booking options|two-market bundle|overlaps|cannot be prorated|"
        r"account note:|only if|approved sku|approved presentation|approved language|"
        r"actual (?:shoe|clip|delivered message|product|render)|handoff",
        q,
        re.I,
    ):
        needs_llm = True

    # Inspect active ad_limits.reason
    for (sid, aid), info in sorted(bundle.ad_limits.items()):
        lim = info.active_limit
        if not lim:
            continue
        rsn = (lim.get("reason") or "").strip()
        low = rsn.lower()

        # Structured finance terms inside active ad_limits.reason
        mc = CONTRIBUTION_PAT.search(rsn)
        if mc:
            c_val = float(mc.group(1))
            mb = FULL_BLOCK_PAT.search(rsn)
            r_price = float(mb.group(1) or mb.group(2)) if mb else (
                float(lim["max_spend_usd"]) if lim.get("max_spend_usd") is not None else None
            )
            rules.contribution_overrides.append(
                AdContributionOverride(
                    ad_id=aid,
                    scope_id=sid,
                    contribution_per_outcome_usd=c_val,
                    reservation_price_usd=r_price,
                    source_id=lim["limit_id"],
                )
            )
            if mb:
                rules.mutually_exclusive_reservations = True
            continue

        # Simple indivisible block price with no qualitative disqualification
        mb = FULL_BLOCK_PAT.search(rsn)
        if mb and not any(
            kw in low for kw in ("only approved", "visibly", "cannot be used", "language", "sku", "handoff")
        ):
            r_price = float(mb.group(1) or mb.group(2))
            rules.mutually_exclusive_reservations = True
            rules.contribution_overrides.append(
                AdContributionOverride(
                    ad_id=aid,
                    scope_id=sid,
                    reservation_price_usd=r_price,
                    source_id=lim["limit_id"],
                )
            )
            continue

        # Exact full-sentence pure-cap boilerplate ONLY (never substring match!)
        # If any caveat/test-slot/qualitative keyword appears, always escalate to LLM.
        if not CAVEAT_KEYWORDS_RE.search(rsn):
            if low in EXACT_BOILERPLATE_REASONS or any(p.match(rsn) for p in PURE_NUMERIC_CAP_PATTERNS):
                continue

        # Any other non-trivial active ad_limit reason -> escalate to LLM rule extraction!
        needs_llm = True

    return rules, needs_llm


class ContributionOverrideModel(BaseModel):
    ad_id: str
    scope_id: Optional[str] = None
    contribution_per_outcome_usd: Optional[float] = None
    incentive_cost_per_outcome_usd: Optional[float] = None
    reservation_price_usd: Optional[float] = None
    source_id: Optional[str] = None


class DisqualifiedPairModel(BaseModel):
    scope_id: str
    ad_id: str
    reason: str
    source_id: Optional[str] = None


class SpendCapOverrideModel(BaseModel):
    scope_id: str
    ad_id: str
    max_spend_usd: float
    source_id: Optional[str] = None


class DiscreteLegModel(BaseModel):
    scope_id: str
    ad_id: str
    spend_usd: float
    projected_outcomes: float = 0.0
    projected_sec_numerator: int = 0
    projected_sec_denominator: int = 0


class DiscreteOptionModel(BaseModel):
    option_id: str
    legs: List[DiscreteLegModel]
    conflicts_with: List[str] = Field(default_factory=list)


class ExtractedRulesModel(BaseModel):
    mutually_exclusive_reservations: bool = Field(
        default=False,
        description="True ONLY if request says full-budget alternatives / use at most one reservation.",
    )
    floor_projected_outcomes: bool = Field(
        default=False,
        description="True if request specifies rounding down projected whole outcomes.",
    )
    require_positive_net_value: bool = Field(
        default=False,
        description="True if request says leave unallocated unless positive net value.",
    )
    apply_secondary_limit_to_combined_rollout: bool = Field(
        default=False,
        description="True if discrete options apply the secondary limit to combined rollout counts.",
    )
    discrete_options: List[DiscreteOptionModel] = Field(default_factory=list)
    disqualified_ads: List[str] = Field(default_factory=list)
    disqualified_pairs: List[DisqualifiedPairModel] = Field(default_factory=list)
    spend_cap_overrides: List[SpendCapOverrideModel] = Field(default_factory=list)
    contribution_overrides: List[ContributionOverrideModel] = Field(default_factory=list)
    needs_raw_media_compliance_check: bool = Field(
        default=False,
        description="True if an active handoff/spec requires visually verifying raw image/video details (e.g., SKU color, logo, exact clip/window) to decide eligibility.",
    )
    visual_check_ad_ids: List[str] = Field(default_factory=list)
    visual_compliance_requirement: str = Field(default="")
    custom_unhandled_notes: List[str] = Field(
        default_factory=list,
        description="Flag any numeric rule or constraint that cannot be represented cleanly by the fields above.",
    )


class VisualAdCheckItem(BaseModel):
    ad_id: str
    compliant: bool
    observed_detail: str = Field(description="Exact visual/audio detail directly seen in the media")


class VisualComplianceModel(BaseModel):
    requirement_summary: str
    ad_verdicts: List[VisualAdCheckItem]


def _model_to_rules(m: ExtractedRulesModel) -> ExtractedRules:
    return ExtractedRules(
        mutually_exclusive_reservations=m.mutually_exclusive_reservations,
        floor_projected_outcomes=m.floor_projected_outcomes,
        require_positive_net_value=m.require_positive_net_value,
        apply_secondary_limit_to_combined_rollout=m.apply_secondary_limit_to_combined_rollout,
        discrete_options=[
            DiscreteBookingOption(
                option_id=o.option_id,
                legs=[
                    DiscreteOptionLeg(
                        scope_id=l.scope_id,
                        ad_id=l.ad_id,
                        spend_usd=l.spend_usd,
                        projected_outcomes=l.projected_outcomes,
                        projected_sec_numerator=l.projected_sec_numerator,
                        projected_sec_denominator=l.projected_sec_denominator,
                    )
                    for l in o.legs
                ],
                conflicts_with=list(o.conflicts_with),
            )
            for o in m.discrete_options
        ],
        disqualified_ads=list(m.disqualified_ads),
        disqualified_pairs=[(p.scope_id, p.ad_id) for p in m.disqualified_pairs],
        spend_cap_overrides={(s.scope_id, s.ad_id): s.max_spend_usd for s in m.spend_cap_overrides},
        contribution_overrides=[
            AdContributionOverride(
                ad_id=c.ad_id,
                scope_id=c.scope_id,
                contribution_per_outcome_usd=c.contribution_per_outcome_usd,
                incentive_cost_per_outcome_usd=c.incentive_cost_per_outcome_usd,
                reservation_price_usd=c.reservation_price_usd,
                source_id=c.source_id,
            )
            for c in m.contribution_overrides
        ],
        custom_unhandled_notes=list(m.custom_unhandled_notes),
    )


def extract_rules_and_verify_visuals(
    bundle: CaseBundle,
    routing: RoutingDecision,
    media_cache: Dict[str, Any],
    dataset_dir: str,
    client: GeminiStructuredClient,
) -> Tuple[ExtractedRules, List[Dict[str, Any]], List[CallUsage]]:
    """Run deterministic rule pre-parsing first; escalate to LLM + active vision only when needed."""
    usages: List[CallUsage] = []
    visual_verdicts: List[Dict[str, Any]] = []

    det_rules, needs_llm_rules = parse_deterministic_rules(bundle)
    if not needs_llm_rules:
        return det_rules, visual_verdicts, usages

    req = bundle.request
    active_limits_payload = []
    for (sid, aid), info in sorted(bundle.ad_limits.items()):
        if info.active_limit:
            active_limits_payload.append(
                {
                    "scope_id": sid,
                    "ad_id": aid,
                    "limit_id": info.active_limit["limit_id"],
                    "max_spend_usd": info.active_limit["max_spend_usd"],
                    "remaining_capacity": info.active_limit["remaining_capacity"],
                    "effective_on": info.active_limit["effective_on"],
                    "reported_on": info.active_limit["reported_on"],
                    "reason": info.active_limit["reason"],
                    "superseded_count": len(info.superseded_limits),
                    "upcoming_count": len(info.upcoming_limits),
                }
            )

    # Compact creative summary for ads delivered in this case
    delivered_ad_ids = sorted({d["ad_id"] for d in bundle.deliveries})
    creatives_payload = []
    for aid in delivered_ad_ids:
        ad = bundle.ads.get(aid, {})
        mp = ad.get("media_path", "")
        cached = (media_cache.get("entries") or {}).get(mp, {}).get("analysis") if mp else None
        creatives_payload.append(
            {
                "ad_id": aid,
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": mp,
                "cached_media": cached,
            }
        )

    scopes_payload = [
        {
            "scope_id": s["scope_id"],
            "region": s["region"],
            "language": s["language"],
            "eligible": s["eligible"],
            "max_spend_usd": s["max_spend_usd"],
        }
        for s in bundle.scopes
    ]

    system_prompt = (
        "You extract structured allocation constraints and financial parameters from a marketing "
        "request and ACTIVE pre-cutoff ad_limits. You NEVER choose final dollar allocations — "
        "a deterministic Python allocator will use your extracted schema.\n"
        "Rules:\n"
        "1. Only use the ACTIVE ad_limits provided (already filtered to reported_on <= as_of and effective_on <= as_of).\n"
        "2. Do NOT disqualify an ad simply because of performance metrics (cost or secondary rate); "
        "Python checks metrics and numeric caps automatically. Only add disqualified_ads / disqualified_pairs "
        "for QUALITATIVE rules in active ad_limits.reason or question (e.g., wrong language body copy, "
        "wrong SKU/colorway, wrong city named, superseded/unapproved placement package).\n"
        "3. If per-ad contribution_per_outcome_usd appears in question or active ad_limits.reason, "
        "extract it into contribution_overrides.\n"
        "4. If question specifies full-budget mutually exclusive alternatives (use at most one), set "
        "mutually_exclusive_reservations=true (and floor_projected_outcomes=true if rounding down).\n"
        "5. ONLY populate `discrete_options` if `question` explicitly describes fixed non-proratable rollout "
        "booking options/bundles with fixed spend and fixed projected outcomes (NEVER put A/B test slot quotes "
        "or normal rollout caps into `discrete_options`). For `conflicts_with`, ONLY list pairs that explicitly "
        "overlap — if a bundle overlaps two standalone buys, the bundle conflicts with each standalone buy, "
        "NOT the two standalone buys with each other!\n"
        "6. If deciding compliance requires visually verifying raw images/videos against an active "
        "handoff spec (e.g., SKU color, contrasting logo, exact visual framing/clip), set "
        "needs_raw_media_compliance_check=true and list the candidate ad_ids."
    )

    user_prompt = json.dumps(
        {
            "case_id": req["case_id"],
            "as_of": req["as_of"],
            "decision_deadline": req["decision_deadline"],
            "budget_usd": float(req["budget_usd"]),
            "objective": req["objective"],
            "outcome_value_usd": req.get("outcome_value_usd"),
            "incentive_cost_usd": req.get("incentive_cost_usd"),
            "secondary_metric": req["secondary_metric"],
            "secondary_operator": req["secondary_operator"],
            "secondary_limit_pct": float(req["secondary_limit_pct"]),
            "question": req["question"],
            "scopes": scopes_payload,
            "active_ad_limits": active_limits_payload,
            "delivered_creatives": creatives_payload,
        },
        ensure_ascii=False,
        indent=2,
    )

    extracted_model, usage = client.generate_structured(
        stage="rule_extraction",
        system_instruction=system_prompt,
        user_prompt=user_prompt,
        response_schema=ExtractedRulesModel,
        temperature=0.0,
    )
    usages.append(usage)
    rules = _model_to_rules(extracted_model)
    # Merge any deterministically parsed contribution overrides if LLM missed them
    existing_ov = {(o.scope_id, o.ad_id) for o in rules.contribution_overrides}
    for dov in det_rules.contribution_overrides:
        if (dov.scope_id, dov.ad_id) not in existing_ov:
            rules.contribution_overrides.append(dov)
    if det_rules.mutually_exclusive_reservations:
        rules.mutually_exclusive_reservations = True
    if det_rules.floor_projected_outcomes:
        rules.floor_projected_outcomes = True
    if det_rules.require_positive_net_value:
        rules.require_positive_net_value = True

    # Guard against LLM misclassifying A/B test quotes as discrete non-proratable rollout bundles
    if rules.discrete_options and not re.search(
        r"fixed booking options|cannot be prorated|two-market bundle|buy each option at most once",
        req.get("question", "") or "",
        re.I,
    ):
        rules.discrete_options = []

    # Targeted Active Vision check on raw media when flagged OR when active handoff explicitly mentions visual inspection
    handoff_visual_hint = any(
        any(
            kw in (lim["reason"] or "").lower()
            for kw in ("visibly", "check the media", "shown in the image", "still must", "sku", "clip", "window")
        )
        for lim in active_limits_payload
    )
    should_run_raw_vision = extracted_model.needs_raw_media_compliance_check or (
        routing.needs_vision and handoff_visual_hint
    )

    if should_run_raw_vision:
        target_aids = extracted_model.visual_check_ad_ids or delivered_ad_ids
        media_files: List[str] = []
        ad_manifest: List[Dict[str, Any]] = []
        for aid in target_aids:
            ad = bundle.ads.get(aid)
            if not ad or not ad.get("media_path"):
                continue
            abs_p = os.path.join(dataset_dir, ad["media_path"])
            if os.path.exists(abs_p):
                media_files.append(abs_p)
                ad_manifest.append(
                    {
                        "media_order_index": len(media_files),
                        "ad_id": aid,
                        "media_path": ad["media_path"],
                        "ad_copy": ad.get("ad_copy"),
                        "cta": ad.get("cta"),
                    }
                )

        if media_files:
            req_text = extracted_model.visual_compliance_requirement or "\n".join(
                f"{l['limit_id']} ({l['scope_id']}, {l['ad_id']}): {l['reason']}"
                for l in active_limits_payload
            )
            vis_sys = (
                "You are verifying raw advertising images/videos against a signed placement handoff "
                "requirement. Examine each attached media file carefully in order. Return compliant=true "
                "ONLY if the media directly satisfies the active requirement; otherwise compliant=false "
                "with the exact visual detail observed."
            )
            vis_prompt = json.dumps(
                {
                    "active_requirement": req_text,
                    "question": req["question"],
                    "attached_media_in_order": ad_manifest,
                },
                ensure_ascii=False,
                indent=2,
            )
            vis_res, vis_usage = client.generate_structured(
                stage="active_vision",
                system_instruction=vis_sys,
                user_prompt=vis_prompt,
                response_schema=VisualComplianceModel,
                media_paths=media_files,
                temperature=0.0,
            )
            usages.append(vis_usage)
            for item in vis_res.ad_verdicts:
                visual_verdicts.append(item.model_dump())
                if not item.compliant and item.ad_id not in rules.disqualified_ads:
                    rules.disqualified_ads.append(item.ad_id)

    return rules, visual_verdicts, usages
