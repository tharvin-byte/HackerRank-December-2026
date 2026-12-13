"""Conservative feature routing flags (fail-open when unsure).

Policy:
- Do NOT trust narrow regexes blindly.
- Whenever a case has any structural OR textual hint of visual/creative/handoff
  constraints, custom math, peer benchmarks, or A/B comparisons — OR when
  confidence is low — turn the corresponding path ON.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from data_loader import CaseBundle


VISION_KEYWORDS = re.compile(
    r"\b(video|clip|shot|opening|opener|timestamp|second|frame|playback|segment|"
    r"image|still|photo|picture|visual|framing|cup|shoe|color|colorway|sku|"
    r"background|swoosh|upper|screen|demo|cut|creative|asset|brief|handoff|"
    r"media|shown|served|displayed|visible|language|copy|caption|message|cta|"
    r"headline|sentence|borrow|peer|competitor)\b",
    re.I,
)

CUSTOM_MATH_KEYWORDS = re.compile(
    r"\b(net value|contribution|incentive|rebate|discount|margin|revenue|profit|"
    r"reservation|full-budget|mutually exclusive|at most one|at most once|"
    r"fixed booking|bundle|overlaps?|prorated|combined projected|expected|"
    r"account-wide|project|forecast|round(?:ing)? down|floor|range|bound|"
    r"interval|uncertainty|worst|best case|arm|fee|setup|minimum|reserve|"
    r"experiment at \$|\$\d+|in time|settle|deadline|days to run|review window|"
    r"capacity|inventory|slots|units left|reverse|reversed|tolerate|"
    r"largest number|per dollar|per 100)\b",
    re.I,
)

RULE_EXTRACTION_KEYWORDS = re.compile(
    r"\b(only if|at most one|cannot be used|only approved|signed off|requires|"
    r"superseded|handoff|reservation|contribution is \$|full \$\d+|"
    r"account note|condition|do not|must visibly|must show|approved language|"
    r"approved sku|approved presentation|exclude|disqualif|block|hold)\b",
    re.I,
)

PEER_KEYWORDS = re.compile(
    r"\b(peer|competitor|rival|benchmark|borrow|similar company|reference extract)\b",
    re.I,
)


@dataclass
class RoutingDecision:
    needs_vision: bool
    needs_custom_math: bool
    needs_rule_extraction: bool
    needs_ab_analysis: bool
    needs_peer_check: bool
    reasons: List[str] = field(default_factory=list)


def classify_case_routing(bundle: CaseBundle) -> RoutingDecision:
    """Conservatively decide which specialist paths to enable for this case."""
    req = bundle.request
    question = req.get("question", "") or ""
    reasons: List[str] = []

    active_limit_texts = [
        info.active_limit["reason"]
        for info in bundle.ad_limits.values()
        if info.active_limit and info.active_limit.get("reason")
    ]
    combined_text = question + "\n" + "\n".join(active_limit_texts)

    # 1. Vision / creative path (fail-open if media exists and text hints at creative/handoff)
    has_media = any(bool(a.get("media_path")) for a in bundle.ads.values())
    has_video_segments = bool(bundle.video_segments)
    has_visual_hint = bool(VISION_KEYWORDS.search(combined_text))
    needs_vision = False
    if has_video_segments:
        needs_vision = True
        reasons.append("vision:video_segment_metrics_present")
    if has_media and has_visual_hint:
        needs_vision = True
        reasons.append("vision:media_present_with_creative_or_handoff_hint")
    # Conservative fallback: if an active limit exists with a long non-trivial reason and media exists
    if has_media and any(len(t) > 90 for t in active_limit_texts):
        needs_vision = True
        reasons.append("vision:detailed_active_ad_limit_reason")

    # 2. Custom math path (fail-open on net_value, incentive, capacity, or custom wording)
    needs_custom_math = False
    if req.get("objective") == "net_value":
        needs_custom_math = True
        reasons.append("math:objective_net_value")
    if req.get("outcome_value_usd") or req.get("incentive_cost_usd"):
        needs_custom_math = True
        reasons.append("math:request_has_value_or_incentive")
    if any(
        info.active_limit and info.active_limit.get("remaining_capacity") is not None
        for info in bundle.ad_limits.values()
    ):
        needs_custom_math = True
        reasons.append("math:remaining_capacity_present")
    if CUSTOM_MATH_KEYWORDS.search(combined_text):
        needs_custom_math = True
        reasons.append("math:custom_math_or_feasibility_hint")

    # 3. Structured rule extraction (fail-open whenever ad_limits.reason or conditional text exists)
    needs_rule_extraction = False
    if active_limit_texts:
        needs_rule_extraction = True
        reasons.append("rules:active_ad_limits_present")
    if RULE_EXTRACTION_KEYWORDS.search(combined_text):
        needs_rule_extraction = True
        reasons.append("rules:conditional_or_constraint_wording")
    if any(
        rep.get("measurement_definition")
        for evs in bundle.outcome_reports.values()
        for rep in evs.values()
    ):
        needs_rule_extraction = True
        reasons.append("rules:measurement_definition_present")

    # 4. A/B comparison analysis
    needs_ab_analysis = bool(bundle.ab_tests) or bool(
        re.search(r"\b(a/b|test|experiment|comparison|arm|follow-up|trial)\b", question, re.I)
    )
    if needs_ab_analysis:
        reasons.append("ab:completed_test_or_test_requested")

    # 5. Peer benchmark / inspiration check
    needs_peer_check = (
        bool(bundle.explicit_ids_in_question.get("delivery_ids"))
        or bool(PEER_KEYWORDS.search(question))
    )
    if needs_peer_check:
        reasons.append("peer:explicit_delivery_or_peer_hint")

    return RoutingDecision(
        needs_vision=needs_vision,
        needs_custom_math=needs_custom_math,
        needs_rule_extraction=needs_rule_extraction,
        needs_ab_analysis=needs_ab_analysis,
        needs_peer_check=needs_peer_check,
        reasons=reasons,
    )
