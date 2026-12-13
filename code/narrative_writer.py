"""Stage 5: Narrative, creative recommendation, A/B comparison, and citation writer.

Python's deterministic allocations and decision_metrics are passed in as FIXED TRUTH.
The LLM writes ONLY:
- creative_recommendations_json
- comparisons_json
- evidence_refs_json
- rationale
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from data_loader import CaseBundle
from llm_client import CallUsage, GeminiStructuredClient
from schemas import AllocationResult, CandidateMetrics, ExtractedRules


TEST_PRICE_RE = re.compile(
    r"\$\d+(?:\.\d+)?\s*(?:per arm|for each arm|each arm|of media|fee|setup|production)|"
    r"experiment at \$\d+|arm(?:s)?\s*(?:at|cost(?:s|ing)?)\s*\$\d+|one-time fee|test price",
    re.I,
)
TEST_DEADLINE_RE = re.compile(
    r"settle in time|finish in time|ready in time|before the .*deadline.*test|"
    r"test.*before.*deadline|test.*in time|days to run|delivery and reporting",
    re.I,
)
VIDEO_ASK_RE = re.compile(
    r"\b(video|opening|opener|shot|timestamp|segment|playback|clip|cut|demo|selector|second)\b",
    re.I,
)


def _fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def _sanitize_comparisons(
    comps: List[Dict[str, Any]],
    question: str,
    ab_summaries: Optional[Dict[str, Dict[str, Any]]] = None,
    python_test_feasibility: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    has_test_price = bool(TEST_PRICE_RE.search(question or "")) or (python_test_feasibility is not None)
    has_test_deadline = bool(TEST_DEADLINE_RE.search(question or "")) or (
        python_test_feasibility is not None and "fits_deadline" in python_test_feasibility
    )
    ab_summaries = ab_summaries or {}
    cleaned: List[Dict[str, Any]] = []
    for c in comps:
        item = dict(c)
        if item.get("status") == "analyzed":
            item.pop("decision_rule", None)
            item.pop("estimated_cost_usd", None)
            item.pop("available_for_test_usd", None)
            item.pop("fits_budget", None)
            item.pop("fits_deadline", None)
            cid = item.get("comparison_id")
            if cid and cid in ab_summaries:
                arms_map = ab_summaries[cid].get("arms", {})
                first_arm = next(iter(arms_map.values()), {})
                if not item.get("arms") and arms_map:
                    item["arms"] = sorted(arms_map.keys())
                if not item.get("varied") and first_arm.get("changed_element"):
                    item["varied"] = [first_arm["changed_element"][:180]]
                if not item.get("held_fixed") and first_arm.get("held_fixed"):
                    item["held_fixed"] = [first_arm["held_fixed"][:180]]
        elif item.get("status") == "proposed":
            item["comparison_id"] = None
            item.pop("finding", None)
            # Always enforce Python-computed test feasibility numbers when present!
            if python_test_feasibility is not None:
                item["estimated_cost_usd"] = python_test_feasibility["estimated_cost_usd"]
                item["available_for_test_usd"] = python_test_feasibility["available_for_test_usd"]
                item["fits_budget"] = python_test_feasibility["fits_budget"]
                if "fits_deadline" in python_test_feasibility:
                    item["fits_deadline"] = python_test_feasibility["fits_deadline"]
                elif not has_test_deadline:
                    item.pop("fits_deadline", None)
            else:
                if not has_test_price:
                    item.pop("estimated_cost_usd", None)
                    item.pop("available_for_test_usd", None)
                    item.pop("fits_budget", None)
                if not has_test_deadline:
                    item.pop("fits_deadline", None)
        cleaned.append(item)
    return cleaned


def _ensure_evidence_refs(
    refs: List[Dict[str, Any]],
    bundle: CaseBundle,
    candidates: List[CandidateMetrics],
    allocation_result: AllocationResult,
) -> List[Dict[str, Any]]:
    """Enrich LLM evidence_refs with complete pre-cutoff DB source_ids used in the decision.

    Preserves all valid LLM-authored citations first, then appends any missing pre-cutoff
    case, scope, outcome-report, secondary-report, active ad-limit, and ab-test IDs.
    """
    req = bundle.request
    out: List[Dict[str, Any]] = []
    seen = set()

    for r in refs or []:
        sid = r.get("source_id")
        if sid and sid not in seen:
            seen.add(sid)
            out.append({"source_id": sid, "detail": r.get("detail", "")})

    def _add(src_id: str, detail: str) -> None:
        if src_id and src_id not in seen:
            seen.add(src_id)
            out.append({"source_id": src_id, "detail": detail})

    _add(
        req["case_id"],
        f"Budget ${req['budget_usd']}, objective {req['objective']}, "
        f"limit {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% as of {req['as_of']}.",
    )

    for comp_id in sorted(bundle.ab_tests.keys()):
        _add(comp_id, f"Completed pre-cutoff A/B comparison {comp_id}.")

    for sc in bundle.scopes:
        if sc.get("eligible") == 1 or sc.get("max_spend_usd") is not None:
            _add(
                sc["scope_id"],
                f"{sc.get('region')} scope eligible={sc.get('eligible')}, max_spend_usd={sc.get('max_spend_usd')}.",
            )

    for c in candidates:
        for rid in c.outcome_report_ids:
            _add(
                rid,
                f"{c.ad_id} in {c.scope_id}: {c.qualifying_outcomes} qualifying outcomes (${c.spend_usd:.2f} spend).",
            )
        for srid in c.secondary_report_ids:
            sec = c.secondary
            if sec.status == "confirmed":
                det = f"{c.ad_id} in {c.scope_id}: {sec.name}={sec.value}% ({sec.numerator}/{sec.denominator})."
            else:
                det = f"{c.ad_id} in {c.scope_id}: {sec.name} status={sec.status} (settles_on={sec.settles_on})."
            _add(srid, det)
        if c.active_limit:
            lid = c.active_limit["limit_id"]
            _add(
                lid,
                f"Active limit for ({c.scope_id}, {c.ad_id}): max_spend_usd={c.active_limit.get('max_spend_usd')}, "
                f"remaining_capacity={c.active_limit.get('remaining_capacity')}.",
            )

    return out


class CreativeRecommendationModel(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonEntryModel(BaseModel):
    status: str = Field(description="'analyzed' for completed test or 'proposed' for future test")
    comparison_id: Optional[str] = None
    arms: List[str]
    varied: List[str]
    held_fixed: List[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRefModel(BaseModel):
    source_id: str
    detail: str


class NarrativeOutputModel(BaseModel):
    creative_recommendations: List[CreativeRecommendationModel] = Field(default_factory=list)
    comparisons: List[ComparisonEntryModel] = Field(default_factory=list)
    evidence_refs: List[EvidenceRefModel] = Field(default_factory=list)
    rationale: str


class CaseNarrativeItemModel(BaseModel):
    case_id: str = Field(description="Exact case_id copied from the input batch")
    creative_recommendations: List[CreativeRecommendationModel] = Field(default_factory=list)
    comparisons: List[ComparisonEntryModel] = Field(default_factory=list)
    evidence_refs: List[EvidenceRefModel] = Field(default_factory=list)
    rationale: str


class BatchNarrativeOutputModel(BaseModel):
    items: List[CaseNarrativeItemModel]


def _clean_dict(d: Dict[str, Any], keep_null_keys: set) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None or k in keep_null_keys}


def _format_video_segments(bundle: CaseBundle) -> Dict[str, List[Dict[str, Any]]]:
    question = bundle.request.get("question", "") or ""
    if not VIDEO_ASK_RE.search(question):
        return {}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for did, segs in bundle.video_segments.items():
        rows = []
        best_ctr = -1.0
        for s in segs:
            starts = s["playbacks_at_start"]
            clicks = s.get("cta_clicks")
            ctr_per_100 = round((clicks / starts) * 100.0, 2) if (clicks is not None and starts > 0) else None
            if ctr_per_100 is not None and ctr_per_100 > best_ctr:
                best_ctr = ctr_per_100
            rows.append(
                {
                    "segment_report_id": s["segment_report_id"],
                    "timestamp_label": f"{_fmt_ms(s['segment_start_ms'])}–{_fmt_ms(s['segment_end_ms'])}",
                    "start_ms": s["segment_start_ms"],
                    "end_ms": s["segment_end_ms"],
                    "playbacks_at_start": starts,
                    "playbacks_at_end": s["playbacks_at_end"],
                    "cta_clicks": clicks,
                    "cta_clicks_per_100_starts": ctr_per_100,
                    "reported_on": s["reported_on"],
                }
            )
        for r in rows:
            if r["cta_clicks_per_100_starts"] is not None and r["cta_clicks_per_100_starts"] == best_ctr and best_ctr > 0:
                r["highest_cta_rate_segment"] = True
        out[did] = rows
    return out


def write_plan_narrative(
    bundle: CaseBundle,
    candidates: List[CandidateMetrics],
    allocation_result: AllocationResult,
    ab_summaries: Dict[str, Dict[str, Any]],
    rules: ExtractedRules,
    visual_verdicts: List[Dict[str, Any]],
    media_cache: Dict[str, Any],
    client: GeminiStructuredClient,
    python_test_feasibility: Optional[Dict[str, Any]] = None,
    verifier_feedback: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], CallUsage]:
    """Generate creative recs, comparisons, evidence refs, and rationale grounded in fixed Python outputs."""
    req = bundle.request

    # Static prefix first (System instructions + campaign brief) for prompt caching when grouped by campaign_id
    system_instruction = (
        "You are a senior marketing analytics strategist writing the final supporting JSON sections "
        "for a campaign budget plan. Python has ALREADY computed the exact verified allocations, "
        "unallocated_budget_usd, and decision_metrics — treat them as fixed facts and never contradict them.\n\n"
        "Strict contract rules:\n"
        "1. creative_recommendations: Return [] for pure budget/allocation/cutoff questions! ONLY populate "
        "creative_recommendations when `question` asks for a creative edit, opening-shot edit, copy/sentence "
        "change, new creative brief, peer creative idea, OR whenever you propose a creative A/B test (copy, "
        "image, or video edit). Put the human-readable timestamp (`00:03–00:04`), verbatim copy line, or image "
        "detail in `reference`, and put the record ID (`video-segment_02`, `ad_139`, etc.) in `source_id`. "
        "For video segments, ALWAYS use the pre-formatted `timestamp_label` from `video_segment_metrics`.\n"
        "2. comparisons: Return [] unless `completed_ab_tests` is non-empty OR `question` asks for an A/B test, "
        "experiment, follow-up test, controlled comparison, or creative edit for a future test! "
        "Whenever you recommend a creative edit to test, ALSO include a `status='proposed'` comparison. "
        "For completed tests (`status='analyzed'`), copy the exact `comparison_id` and arm IDs, state primary & "
        "secondary numbers and which arm passed in `finding`, and leave `decision_rule` null. "
        "For proposed tests (`status='proposed'`), set `comparison_id=null`, isolate ONE change in `varied`, "
        "list constants in `held_fixed`, and state primary + secondary pass criteria in `decision_rule`. "
        "ONLY set `estimated_cost_usd`, `available_for_test_usd` (= unallocated_budget_usd), and `fits_budget` "
        "when `question` states test prices/fees — and ALWAYS sum BOTH arms (2 * per_arm_cost) plus any one-time "
        "fees for `estimated_cost_usd`. ONLY set `fits_deadline` when `question` states a deadline for the test result.\n"
        "3. evidence_refs: Cite ONLY valid pre-cutoff source_ids present in the provided evidence "
        "(case_id, scope_id, delivery_id, outcome-report_*, secondary-report_*, ad-limit_*, ab-test_*, "
        "video-segment_*, ad_*). Never invent or cite any future record.\n"
        "4. rationale: Concise, direct 2–4 sentences explaining what gets funded, what is rejected/held "
        "(and why, including pending settlement dates vs decision_deadline), and answering every sub-question "
        "in `question`.\n\n"
        "Campaign Brief:\n"
        f"{bundle.brief_text}"
    )

    # Assemble grounded case evidence payload
    delivered_ad_ids = sorted({d["ad_id"] for d in bundle.deliveries})
    creatives = []
    for aid in delivered_ad_ids:
        ad = bundle.ads.get(aid, {})
        mp = ad.get("media_path", "")
        creatives.append(
            {
                "ad_id": aid,
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": mp,
                "media_analysis": (media_cache.get("entries") or {}).get(mp, {}).get("analysis") if mp else None,
            }
        )

    peers = []
    for d in bundle.referenced_peer_deliveries:
        ad = bundle.ads.get(d["ad_id"], {})
        mp = ad.get("media_path", "")
        did = d["delivery_id"]
        peers.append(
            {
                "delivery": d,
                "scope": bundle.referenced_peer_scopes.get(d["scope_id"]),
                "ad": {
                    "ad_id": d["ad_id"],
                    "brand": ad.get("brand"),
                    "ad_copy": ad.get("ad_copy"),
                    "cta": ad.get("cta"),
                    "media_path": mp,
                    "media_analysis": (media_cache.get("entries") or {}).get(mp, {}).get("analysis") if mp else None,
                },
                "outcomes": bundle.referenced_peer_outcomes.get(did, {}),
                "secondary": bundle.referenced_peer_secondary.get(did, {}),
            }
        )

    cand_summary = []
    for c in candidates:
        cand_summary.append(
            {
                "scope_id": c.scope_id,
                "region": c.scope.get("region"),
                "eligible": c.scope.get("eligible"),
                "scope_max_spend_usd": c.scope.get("max_spend_usd"),
                "ad_id": c.ad_id,
                "delivery_ids": c.delivery_ids,
                "spend_usd": round(c.spend_usd, 2),
                "qualifying_outcomes": c.qualifying_outcomes,
                "primary": c.primary.__dict__,
                "secondary": c.secondary.__dict__,
                "projected_outcomes": c.projected_outcomes,
                "projected_net_value": c.projected_net_value,
                "active_limit": c.active_limit,
                "upcoming_limits": c.upcoming_limits,
                "effective_ad_cap_usd": c.effective_ad_cap_usd,
                "remaining_capacity": c.remaining_capacity,
                "measurement_definitions": c.measurement_definitions,
                "outcome_report_ids": c.outcome_report_ids,
                "secondary_report_ids": c.secondary_report_ids,
                "disqualification_reasons": c.disqualification_reasons,
            }
        )

    payload: Dict[str, Any] = {
        "request": req,
        "fixed_python_decision": {
            "allocations": [a.to_dict() for a in allocation_result.allocations],
            "unallocated_budget_usd": allocation_result.unallocated_budget_usd,
            "mode_used": allocation_result.mode_used,
            "notes": allocation_result.notes,
        },
        "python_test_feasibility": python_test_feasibility,
        "candidates": cand_summary,
        "completed_ab_tests": ab_summaries,
        "video_segment_metrics": _format_video_segments(bundle),
        "creatives": creatives,
        "visual_compliance_verdicts": visual_verdicts,
        "peer_deliveries": peers,
        "unhandled_rule_notes": rules.custom_unhandled_notes,
    }
    if verifier_feedback:
        payload["VERIFIER_ERRORS_TO_FIX"] = verifier_feedback

    parsed, usage = client.generate_structured(
        stage="narrative_writer",
        system_instruction=system_instruction,
        user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
        response_schema=NarrativeOutputModel,
        temperature=0.0,
    )

    creative_recs = [
        _clean_dict(c.model_dump(), {"ad_variant_id"}) for c in parsed.creative_recommendations
    ]
    comparisons = _sanitize_comparisons(
        [_clean_dict(c.model_dump(), {"comparison_id"}) for c in parsed.comparisons],
        req.get("question", ""),
        ab_summaries=ab_summaries,
        python_test_feasibility=python_test_feasibility,
    )
    evidence_refs = _ensure_evidence_refs(
        [e.model_dump() for e in parsed.evidence_refs],
        bundle=bundle,
        candidates=candidates,
        allocation_result=allocation_result,
    )

    return (
        {
            "creative_recommendations": creative_recs,
            "comparisons": comparisons,
            "evidence_refs": evidence_refs,
            "rationale": " ".join((parsed.rationale or "").split()),
        },
        usage,
    )


def write_campaign_narrative_batch(
    case_contexts: List[Dict[str, Any]],
    media_cache: Dict[str, Any],
    client: GeminiStructuredClient,
) -> Tuple[Dict[str, Dict[str, Any]], CallUsage]:
    """Batch up to 6 cases from the SAME campaign_id into ONE structured Gemini call.

    Shares the campaign brief and campaign creatives/media analysis once across the batch.
    Returns (case_id -> narrative_dict, CallUsage). Any omitted case is handled by
    single-case fallback in the caller.
    """
    first_bundle: CaseBundle = case_contexts[0]["bundle"]
    brief_text = first_bundle.brief_text

    # Collect shared creatives across the batch once
    all_ads: Dict[str, Dict[str, Any]] = {}
    for ctx in case_contexts:
        b: CaseBundle = ctx["bundle"]
        for d in b.deliveries + b.referenced_peer_deliveries:
            aid = d["ad_id"]
            if aid not in all_ads and aid in b.ads:
                ad = b.ads[aid]
                mp = ad.get("media_path", "")
                all_ads[aid] = {
                    "ad_id": aid,
                    "ad_source": ad.get("ad_source"),
                    "brand": ad.get("brand"),
                    "ad_copy": ad.get("ad_copy"),
                    "cta": ad.get("cta"),
                    "media_path": mp,
                    "media_analysis": (media_cache.get("entries") or {}).get(mp, {}).get("analysis") if mp else None,
                }

    system_instruction = (
        "You are a senior marketing analytics strategist writing the final supporting JSON sections "
        "for a batch of independent campaign budget requests from the SAME campaign. Return ONE "
        "`CaseNarrativeItemModel` per request in `items`, echoing its exact `case_id`.\n\n"
        "For EACH case independently, Python has ALREADY computed the exact verified allocations, "
        "unallocated_budget_usd, and decision_metrics — treat them as fixed facts and never mix data across cases.\n"
        "Strict contract rules per case:\n"
        "1. creative_recommendations: Return [] for pure budget/allocation/cutoff questions! ONLY populate "
        "creative_recommendations when THAT case's `question` asks for a creative edit, opening-shot edit, "
        "copy/sentence change, new creative brief, peer creative idea, OR whenever you propose a creative A/B test. "
        "Put the human-readable timestamp (`00:03–00:04`), verbatim copy line, or image detail in `reference`, and "
        "put the record ID (`video-segment_02`, `ad_139`, etc.) in `source_id`. For video segments, ALWAYS use "
        "the pre-formatted `timestamp_label` from `video_segment_metrics`.\n"
        "2. comparisons: Return [] unless THAT case's `completed_ab_tests` is non-empty OR `question` asks for "
        "an A/B test, experiment, follow-up test, controlled comparison, or creative edit for a future test! "
        "Whenever you recommend a creative edit to test, ALSO include a `status='proposed'` comparison. "
        "For completed tests (`status='analyzed'`), copy the exact `comparison_id` and arm IDs, report primary & "
        "secondary results in `finding`, and leave `decision_rule` null. "
        "For proposed tests (`status='proposed'`), set `comparison_id=null`, isolate ONE change in `varied`, "
        "list constants in `held_fixed`, and state primary + secondary pass criteria in `decision_rule`. "
        "ONLY include `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` when `question` states "
        "test prices/fees — and ALWAYS sum BOTH arms (2 * per_arm_cost) plus any one-time fees for `estimated_cost_usd`. "
        "ONLY include `fits_deadline` when `question` gives a deadline for the test result.\n"
        "3. evidence_refs: Cite ONLY valid pre-cutoff source_ids present in THAT case's evidence "
        "(case_id, scope_id, delivery_id, outcome-report_*, secondary-report_*, ad-limit_*, ab-test_*, "
        "video-segment_*, ad_*). Never cite future records or IDs from another case.\n"
        "4. rationale: Concise 2–4 sentences explaining what gets funded, what is rejected/held (including pending "
        "settles_on vs decision_deadline), and answering every sub-question in THAT case's `question`.\n\n"
        "Shared Campaign Brief:\n"
        f"{brief_text}"
    )

    cases_payload = []
    for ctx in case_contexts:
        b: CaseBundle = ctx["bundle"]
        cands: List[CandidateMetrics] = ctx["candidates"]
        alloc_res: AllocationResult = ctx["allocation_result"]
        rules: ExtractedRules = ctx["rules"]
        req = b.request

        cand_rows = []
        for c in cands:
            cand_rows.append(
                {
                    "scope_id": c.scope_id,
                    "region": c.scope.get("region"),
                    "eligible": c.scope.get("eligible"),
                    "scope_max_spend_usd": c.scope.get("max_spend_usd"),
                    "ad_id": c.ad_id,
                    "delivery_ids": c.delivery_ids,
                    "spend_usd": round(c.spend_usd, 2),
                    "qualifying_outcomes": c.qualifying_outcomes,
                    "primary": c.primary.__dict__,
                    "secondary": c.secondary.__dict__,
                    "projected_outcomes": c.projected_outcomes,
                    "projected_net_value": c.projected_net_value,
                    "active_limit": c.active_limit,
                    "upcoming_limits": c.upcoming_limits,
                    "effective_ad_cap_usd": c.effective_ad_cap_usd,
                    "remaining_capacity": c.remaining_capacity,
                    "measurement_definitions": c.measurement_definitions,
                    "outcome_report_ids": c.outcome_report_ids,
                    "secondary_report_ids": c.secondary_report_ids,
                    "disqualification_reasons": c.disqualification_reasons,
                }
            )

        peers = []
        for d in b.referenced_peer_deliveries:
            did = d["delivery_id"]
            peers.append(
                {
                    "delivery": d,
                    "scope": b.referenced_peer_scopes.get(d["scope_id"]),
                    "outcomes": b.referenced_peer_outcomes.get(did, {}),
                    "secondary": b.referenced_peer_secondary.get(did, {}),
                }
            )

        cases_payload.append(
            {
                "case_id": req["case_id"],
                "request": req,
                "fixed_python_decision": {
                    "allocations": [a.to_dict() for a in alloc_res.allocations],
                    "unallocated_budget_usd": alloc_res.unallocated_budget_usd,
                    "mode_used": alloc_res.mode_used,
                },
                "python_test_feasibility": ctx.get("python_test_feasibility"),
                "candidates": cand_rows,
                "completed_ab_tests": ctx["ab_summaries"],
                "video_segment_metrics": _format_video_segments(b),
                "visual_compliance_verdicts": ctx["visual_verdicts"],
                "peer_deliveries": peers,
                "unhandled_rule_notes": rules.custom_unhandled_notes,
            }
        )

    user_prompt = json.dumps(
        {
            "shared_campaign_creatives": list(all_ads.values()),
            "cases": cases_payload,
        },
        ensure_ascii=False,
        indent=2,
    )

    parsed, usage = client.generate_structured(
        stage="narrative_writer_batch",
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        response_schema=BatchNarrativeOutputModel,
        temperature=0.0,
    )

    ctx_by_cid = {ctx["req"]["case_id"]: ctx for ctx in case_contexts}
    results: Dict[str, Dict[str, Any]] = {}
    for item in parsed.items:
        ctx = ctx_by_cid.get(item.case_id)
        q_txt = ctx["req"].get("question", "") if ctx else ""
        ab_s = ctx["ab_summaries"] if ctx else {}
        refs = [e.model_dump() for e in item.evidence_refs]
        if ctx:
            refs = _ensure_evidence_refs(refs, ctx["bundle"], ctx["candidates"], ctx["allocation_result"])
        results[item.case_id] = {
            "creative_recommendations": [
                _clean_dict(c.model_dump(), {"ad_variant_id"}) for c in item.creative_recommendations
            ],
            "comparisons": _sanitize_comparisons(
                [_clean_dict(c.model_dump(), {"comparison_id"}) for c in item.comparisons],
                q_txt,
                ab_summaries=ab_s,
                python_test_feasibility=ctx.get("python_test_feasibility") if ctx else None,
            ),
            "evidence_refs": refs,
            "rationale": " ".join((item.rationale or "").split()),
        }
    return results, usage
