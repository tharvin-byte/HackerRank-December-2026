"""LangGraph StateGraph orchestrating the deterministic core + Gemini LLM nodes.

Graph topology:
  harvest_evidence (Python)
      -> route_case (Python, conservative fail-open)
      -> extract_rules_and_vision (Gemini, conditional)
      -> compute_and_allocate (Python — decides ALL allocations)
      -> write_narrative (Gemini — creative/comparisons/citations/rationale only)
      -> verify_plan (Python — guardrail, eligibility, caps, capacity, reconciliation, cutoff)
      --[fail & retries < 2]--> write_narrative
      --[pass or max retries]--> END
"""

from __future__ import annotations

import json
import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from allocator import allocate_budget
from data_loader import CaseBundle, DatasetLoader
from llm_client import GeminiStructuredClient
from metrics import compute_ab_test_summaries, compute_case_candidates
from narrative_writer import write_plan_narrative
from routing import RoutingDecision, classify_case_routing
from rule_extractor import extract_rules_and_verify_visuals
from schemas import AllocationResult, CandidateMetrics, ExtractedRules, VerificationResult
from verifier import PlanVerifier


class AgentState(TypedDict, total=False):
    request: Dict[str, Any]
    bundle: CaseBundle
    routing: RoutingDecision
    rules: ExtractedRules
    visual_verdicts: List[Dict[str, Any]]
    candidates: List[CandidateMetrics]
    ab_summaries: Dict[str, Dict[str, Any]]
    allocation_result: AllocationResult
    narrative: Dict[str, Any]
    output_row: Dict[str, Any]
    verification: VerificationResult
    retry_count: int
    trace_events: Annotated[List[Dict[str, Any]], operator.add]
    token_usage: Annotated[List[Dict[str, Any]], operator.add]


def _fmt_budget_num(val: float) -> str:
    return str(int(val)) if float(val).is_integer() else f"{round(val, 2)}"


def build_campaign_graph(
    dataset_dir: str,
    media_cache: Dict[str, Any],
    client: GeminiStructuredClient,
    max_retries: int = 2,
):
    """Compile and return the LangGraph StateGraph for campaign decisions."""
    loader = DatasetLoader(dataset_dir)
    verifier = PlanVerifier(dataset_dir)

    def harvest_evidence_node(state: AgentState) -> Dict[str, Any]:
        req = state["request"]
        bundle = loader.load_case(req)
        return {
            "bundle": bundle,
            "retry_count": 0,
            "trace_events": [
                {
                    "node": "harvest_evidence",
                    "case_id": req["case_id"],
                    "as_of": req["as_of"],
                    "scopes": len(bundle.scopes),
                    "deliveries": len(bundle.deliveries),
                    "active_limits": sum(1 for v in bundle.ad_limits.values() if v.active_limit),
                    "upcoming_limits": sum(len(v.upcoming_limits) for v in bundle.ad_limits.values()),
                    "ab_tests": list(bundle.ab_tests.keys()),
                    "peer_deliveries": [d["delivery_id"] for d in bundle.referenced_peer_deliveries],
                }
            ],
        }

    def route_case_node(state: AgentState) -> Dict[str, Any]:
        rd = classify_case_routing(state["bundle"])
        return {
            "routing": rd,
            "trace_events": [
                {
                    "node": "route_case",
                    "needs_vision": rd.needs_vision,
                    "needs_custom_math": rd.needs_custom_math,
                    "needs_rule_extraction": rd.needs_rule_extraction,
                    "needs_ab_analysis": rd.needs_ab_analysis,
                    "needs_peer_check": rd.needs_peer_check,
                    "reasons": rd.reasons,
                }
            ],
        }

    def extract_rules_node(state: AgentState) -> Dict[str, Any]:
        rules, visual_verdicts, usages = extract_rules_and_verify_visuals(
            bundle=state["bundle"],
            routing=state["routing"],
            media_cache=media_cache,
            dataset_dir=dataset_dir,
            client=client,
        )
        return {
            "rules": rules,
            "visual_verdicts": visual_verdicts,
            "token_usage": [u.to_dict() for u in usages],
            "trace_events": [
                {
                    "node": "extract_rules_and_vision",
                    "mutually_exclusive": rules.mutually_exclusive_reservations,
                    "discrete_options": len(rules.discrete_options),
                    "disqualified_ads": rules.disqualified_ads,
                    "disqualified_pairs": [list(p) for p in rules.disqualified_pairs],
                    "contribution_overrides": len(rules.contribution_overrides),
                    "visual_verdicts": visual_verdicts,
                    "unhandled_notes": rules.custom_unhandled_notes,
                }
            ],
        }

    def compute_and_allocate_node(state: AgentState) -> Dict[str, Any]:
        req = state["request"]
        bundle = state["bundle"]
        rules = state.get("rules") or ExtractedRules()
        candidates = compute_case_candidates(bundle, rules)
        ab_summaries = compute_ab_test_summaries(bundle)
        alloc_res = allocate_budget(
            budget_usd=float(req["budget_usd"]),
            objective=req["objective"],
            candidates=candidates,
            rules=rules,
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=float(req["secondary_limit_pct"]),
        )
        return {
            "candidates": candidates,
            "ab_summaries": ab_summaries,
            "allocation_result": alloc_res,
            "trace_events": [
                {
                    "node": "compute_and_allocate",
                    "mode_used": alloc_res.mode_used,
                    "allocations": [a.to_dict() for a in alloc_res.allocations],
                    "unallocated_budget_usd": alloc_res.unallocated_budget_usd,
                    "unhandled_math_flags": [
                        f"{c.scope_id}/{c.ad_id}:{fl}"
                        for c in candidates
                        for fl in c.unhandled_math_flags
                    ],
                }
            ],
        }

    def write_narrative_node(state: AgentState) -> Dict[str, Any]:
        prev_v = state.get("verification")
        feedback = prev_v.errors if (prev_v and not prev_v.passed) else None
        narrative, usage = write_plan_narrative(
            bundle=state["bundle"],
            candidates=state["candidates"],
            allocation_result=state["allocation_result"],
            ab_summaries=state["ab_summaries"],
            rules=state.get("rules") or ExtractedRules(),
            visual_verdicts=state.get("visual_verdicts") or [],
            media_cache=media_cache,
            client=client,
            verifier_feedback=feedback,
        )
        req = state["request"]
        alloc_res = state["allocation_result"]
        row = {
            "case_id": req["case_id"],
            "allocations_json": json.dumps(
                [a.to_dict() for a in alloc_res.allocations], ensure_ascii=False, separators=(",", ":")
            ),
            "unallocated_budget_usd": _fmt_budget_num(alloc_res.unallocated_budget_usd),
            "decision_metrics_json": json.dumps(
                [c.to_decision_metric_dict() for c in state["candidates"]],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "creative_recommendations_json": json.dumps(
                narrative["creative_recommendations"], ensure_ascii=False, separators=(",", ":")
            ),
            "comparisons_json": json.dumps(
                narrative["comparisons"], ensure_ascii=False, separators=(",", ":")
            ),
            "evidence_refs_json": json.dumps(
                narrative["evidence_refs"], ensure_ascii=False, separators=(",", ":")
            ),
            "rationale": narrative["rationale"],
        }
        return {
            "narrative": narrative,
            "output_row": row,
            "token_usage": [usage.to_dict()],
            "trace_events": [
                {
                    "node": "write_narrative",
                    "attempt": state.get("retry_count", 0) + 1,
                    "creative_recs_count": len(narrative["creative_recommendations"]),
                    "comparisons_count": len(narrative["comparisons"]),
                    "evidence_refs_count": len(narrative["evidence_refs"]),
                }
            ],
        }

    def verify_plan_node(state: AgentState) -> Dict[str, Any]:
        v = verifier.verify_row(
            request=state["request"],
            row=state["output_row"],
            bundle=state["bundle"],
            rules=state.get("rules"),
        )
        retries = state.get("retry_count", 0) + (0 if v.passed else 1)
        return {
            "verification": v,
            "retry_count": retries,
            "trace_events": [
                {
                    "node": "verify_plan",
                    "passed": v.passed,
                    "errors": v.errors,
                    "warnings": v.warnings,
                }
            ],
        }

    def after_verify(state: AgentState) -> str:
        v = state["verification"]
        if v.passed or state.get("retry_count", 0) >= max_retries:
            return END
        return "write_narrative"

    graph = StateGraph(AgentState)
    graph.add_node("harvest_evidence", harvest_evidence_node)
    graph.add_node("route_case", route_case_node)
    graph.add_node("extract_rules_and_vision", extract_rules_node)
    graph.add_node("compute_and_allocate", compute_and_allocate_node)
    graph.add_node("write_narrative", write_narrative_node)
    graph.add_node("verify_plan", verify_plan_node)

    graph.set_entry_point("harvest_evidence")
    graph.add_edge("harvest_evidence", "route_case")
    graph.add_edge("route_case", "extract_rules_and_vision")
    graph.add_edge("extract_rules_and_vision", "compute_and_allocate")
    graph.add_edge("compute_and_allocate", "write_narrative")
    graph.add_edge("write_narrative", "verify_plan")
    graph.add_conditional_edges("verify_plan", after_verify, {END: END, "write_narrative": "write_narrative"})

    return graph.compile()
