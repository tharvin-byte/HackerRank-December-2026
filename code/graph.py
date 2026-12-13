"""Single unified LangGraph StateGraph for both single-case (batch=1) and campaign-batch (batch=N) execution.

Eliminates dual code paths: EVERY case — whether run 1-by-1 or batched 6-per-campaign —
executes through the exact same LangGraph nodes and trace schema:

  harvest_evidence (Python)
      -> route_cases (Python, conservative fail-open)
      -> extract_rules_and_vision (Python pre-parser + conditional Gemini / Active Vision)
      -> compute_and_allocate (Python — decides ALL allocations & test feasibility math)
      -> write_narratives (Gemini — batched for N>1 or single for N=1; creative/A/B/refs/rationale)
      -> verify_plans (Python — guardrail, combined-bundle check, eligibility, caps, capacity, cutoff)
      --[any case failed & attempt < max_retries]--> retry_failed_cases (single-case Gemini fix)
      --[all pass or max_retries reached]--> END
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from allocator import allocate_budget
from data_loader import CaseBundle, DatasetLoader
from llm_client import GeminiStructuredClient
from metrics import (
    compute_ab_test_summaries,
    compute_case_candidates,
    extract_and_compute_test_feasibility,
)
from narrative_writer import write_campaign_narrative_batch, write_plan_narrative
from routing import RoutingDecision, classify_case_routing
from rule_extractor import extract_rules_and_verify_visuals
from schemas import AllocationResult, CandidateMetrics, ExtractedRules, VerificationResult
from verifier import PlanVerifier


def _fmt_budget_num(val: float) -> str:
    return str(int(val)) if float(val).is_integer() else f"{round(val, 2)}"


def _serialize_rules(rules: ExtractedRules) -> Dict[str, Any]:
    d = dataclasses.asdict(rules)
    d["disqualified_pairs"] = [list(p) for p in rules.disqualified_pairs]
    d["spend_cap_overrides"] = [
        {"scope_id": k[0], "ad_id": k[1], "max_spend_usd": v}
        for k, v in rules.spend_cap_overrides.items()
    ]
    return d


def _assemble_row(
    req: Dict[str, Any],
    alloc_res: AllocationResult,
    candidates: List[CandidateMetrics],
    narrative: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "case_id": req["case_id"],
        "allocations_json": json.dumps(
            [a.to_dict() for a in alloc_res.allocations], ensure_ascii=False, separators=(",", ":")
        ),
        "unallocated_budget_usd": _fmt_budget_num(alloc_res.unallocated_budget_usd),
        "decision_metrics_json": json.dumps(
            [c.to_decision_metric_dict() for c in candidates], ensure_ascii=False, separators=(",", ":")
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


class CampaignBatchState(TypedDict, total=False):
    batch_id: str
    campaign_id: str
    requests: List[Dict[str, Any]]
    bundles: Dict[str, CaseBundle]
    routings: Dict[str, RoutingDecision]
    rules_by_case: Dict[str, ExtractedRules]
    visual_verdicts_by_case: Dict[str, List[Dict[str, Any]]]
    candidates_by_case: Dict[str, List[CandidateMetrics]]
    ab_summaries_by_case: Dict[str, Dict[str, Dict[str, Any]]]
    allocations_by_case: Dict[str, AllocationResult]
    test_feasibility_by_case: Dict[str, Optional[Dict[str, Any]]]
    narratives_by_case: Dict[str, Dict[str, Any]]
    output_rows_by_case: Dict[str, Dict[str, Any]]
    verifications_by_case: Dict[str, VerificationResult]
    retry_counts_by_case: Dict[str, int]
    trace_events_by_case: Dict[str, List[Dict[str, Any]]]
    per_case_usage: Dict[str, List[Dict[str, Any]]]
    batch_usage: List[Dict[str, Any]]
    round_num: int


def build_campaign_batch_graph(
    dataset_dir: str,
    media_cache: Dict[str, Any],
    client: GeminiStructuredClient,
    max_retries: int = 2,
):
    """Compile the single canonical LangGraph StateGraph for batches of 1..N requests."""
    loader = DatasetLoader(dataset_dir)
    verifier = PlanVerifier(dataset_dir)

    def harvest_evidence_node(state: CampaignBatchState) -> Dict[str, Any]:
        bundles: Dict[str, CaseBundle] = {}
        traces: Dict[str, List[Dict[str, Any]]] = {}
        usages: Dict[str, List[Dict[str, Any]]] = {}
        retries: Dict[str, int] = {}
        for req in state["requests"]:
            cid = req["case_id"]
            b = loader.load_case(req)
            bundles[cid] = b
            retries[cid] = 0
            usages[cid] = []
            traces[cid] = [
                {
                    "node": "harvest_evidence",
                    "case_id": cid,
                    "as_of": req["as_of"],
                    "scopes": len(b.scopes),
                    "deliveries": len(b.deliveries),
                    "active_limits": sum(1 for v in b.ad_limits.values() if v.active_limit),
                    "upcoming_limits": sum(len(v.upcoming_limits) for v in b.ad_limits.values()),
                    "ab_tests": list(b.ab_tests.keys()),
                    "peer_deliveries": [d["delivery_id"] for d in b.referenced_peer_deliveries],
                }
            ]
        return {
            "bundles": bundles,
            "trace_events_by_case": traces,
            "per_case_usage": usages,
            "retry_counts_by_case": retries,
            "batch_usage": [],
            "round_num": 0,
        }

    def route_cases_node(state: CampaignBatchState) -> Dict[str, Any]:
        routings: Dict[str, RoutingDecision] = {}
        traces = {k: list(v) for k, v in state["trace_events_by_case"].items()}
        for req in state["requests"]:
            cid = req["case_id"]
            rd = classify_case_routing(state["bundles"][cid])
            routings[cid] = rd
            traces[cid].append(
                {
                    "node": "route_cases",
                    "needs_vision": rd.needs_vision,
                    "needs_custom_math": rd.needs_custom_math,
                    "needs_rule_extraction": rd.needs_rule_extraction,
                    "needs_ab_analysis": rd.needs_ab_analysis,
                    "needs_peer_check": rd.needs_peer_check,
                    "reasons": rd.reasons,
                }
            )
        return {"routings": routings, "trace_events_by_case": traces}

    def extract_rules_node(state: CampaignBatchState) -> Dict[str, Any]:
        rules_map: Dict[str, ExtractedRules] = {}
        vis_map: Dict[str, List[Dict[str, Any]]] = {}
        traces = {k: list(v) for k, v in state["trace_events_by_case"].items()}
        usages = {k: list(v) for k, v in state["per_case_usage"].items()}

        for req in state["requests"]:
            cid = req["case_id"]
            rules, vis_verdicts, call_usages = extract_rules_and_verify_visuals(
                bundle=state["bundles"][cid],
                routing=state["routings"][cid],
                media_cache=media_cache,
                dataset_dir=dataset_dir,
                client=client,
            )
            rules_map[cid] = rules
            vis_map[cid] = vis_verdicts
            usages[cid].extend(u.to_dict() for u in call_usages)
            traces[cid].append(
                {
                    "node": "extract_rules_and_vision",
                    "extracted_rules": _serialize_rules(rules),
                    "visual_verdicts": vis_verdicts,
                }
            )
        return {
            "rules_by_case": rules_map,
            "visual_verdicts_by_case": vis_map,
            "trace_events_by_case": traces,
            "per_case_usage": usages,
        }

    def compute_and_allocate_node(state: CampaignBatchState) -> Dict[str, Any]:
        cands_map: Dict[str, List[CandidateMetrics]] = {}
        ab_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
        alloc_map: Dict[str, AllocationResult] = {}
        feas_map: Dict[str, Optional[Dict[str, Any]]] = {}
        traces = {k: list(v) for k, v in state["trace_events_by_case"].items()}

        for req in state["requests"]:
            cid = req["case_id"]
            b = state["bundles"][cid]
            rules = state["rules_by_case"][cid]
            cands = compute_case_candidates(b, rules)
            ab_sum = compute_ab_test_summaries(b)
            alloc_res = allocate_budget(
                budget_usd=float(req["budget_usd"]),
                objective=req["objective"],
                candidates=cands,
                rules=rules,
                secondary_operator=req["secondary_operator"],
                secondary_limit_pct=float(req["secondary_limit_pct"]),
            )
            test_feas = extract_and_compute_test_feasibility(
                bundle=b,
                available_for_test_usd=alloc_res.unallocated_budget_usd,
            )
            cands_map[cid] = cands
            ab_map[cid] = ab_sum
            alloc_map[cid] = alloc_res
            feas_map[cid] = test_feas
            traces[cid].append(
                {
                    "node": "compute_and_allocate",
                    "mode_used": alloc_res.mode_used,
                    "allocations": [a.to_dict() for a in alloc_res.allocations],
                    "unallocated_budget_usd": alloc_res.unallocated_budget_usd,
                    "python_test_feasibility": test_feas,
                    "unhandled_math_flags": [
                        f"{c.scope_id}/{c.ad_id}:{fl}" for c in cands for fl in c.unhandled_math_flags
                    ],
                }
            )
        return {
            "candidates_by_case": cands_map,
            "ab_summaries_by_case": ab_map,
            "allocations_by_case": alloc_map,
            "test_feasibility_by_case": feas_map,
            "trace_events_by_case": traces,
        }

    def write_narratives_node(state: CampaignBatchState) -> Dict[str, Any]:
        reqs = state["requests"]
        narratives: Dict[str, Dict[str, Any]] = {}
        rows: Dict[str, Dict[str, Any]] = {}
        traces = {k: list(v) for k, v in state["trace_events_by_case"].items()}
        usages = {k: list(v) for k, v in state["per_case_usage"].items()}
        b_usages = list(state.get("batch_usage") or [])

        if len(reqs) == 1:
            req = reqs[0]
            cid = req["case_id"]
            narr, u = write_plan_narrative(
                bundle=state["bundles"][cid],
                candidates=state["candidates_by_case"][cid],
                allocation_result=state["allocations_by_case"][cid],
                ab_summaries=state["ab_summaries_by_case"][cid],
                rules=state["rules_by_case"][cid],
                visual_verdicts=state["visual_verdicts_by_case"][cid],
                media_cache=media_cache,
                client=client,
                python_test_feasibility=state["test_feasibility_by_case"][cid],
            )
            narratives[cid] = narr
            rows[cid] = _assemble_row(req, state["allocations_by_case"][cid], state["candidates_by_case"][cid], narr)
            usages[cid].append(u.to_dict())
            traces[cid].append({"node": "write_narratives", "mode": "single", "attempt": 1})
        else:
            ctxs = []
            for req in reqs:
                cid = req["case_id"]
                ctxs.append(
                    {
                        "req": req,
                        "bundle": state["bundles"][cid],
                        "candidates": state["candidates_by_case"][cid],
                        "allocation_result": state["allocations_by_case"][cid],
                        "ab_summaries": state["ab_summaries_by_case"][cid],
                        "rules": state["rules_by_case"][cid],
                        "visual_verdicts": state["visual_verdicts_by_case"][cid],
                        "python_test_feasibility": state["test_feasibility_by_case"][cid],
                    }
                )
            try:
                batch_map, bu = write_campaign_narrative_batch(
                    case_contexts=ctxs, media_cache=media_cache, client=client
                )
                bu_d = bu.to_dict()
                bu_d["batch_id"] = state.get("batch_id", "")
                bu_d["campaign_id"] = state.get("campaign_id", "")
                bu_d["case_ids"] = [r["case_id"] for r in reqs]
                b_usages.append(bu_d)
            except Exception as exc:
                batch_map = {}
                for req in reqs:
                    traces[req["case_id"]].append({"node": "write_narratives", "batch_error": str(exc)[:200]})

            for req in reqs:
                cid = req["case_id"]
                narr = batch_map.get(cid)
                if narr is None:
                    narr, u = write_plan_narrative(
                        bundle=state["bundles"][cid],
                        candidates=state["candidates_by_case"][cid],
                        allocation_result=state["allocations_by_case"][cid],
                        ab_summaries=state["ab_summaries_by_case"][cid],
                        rules=state["rules_by_case"][cid],
                        visual_verdicts=state["visual_verdicts_by_case"][cid],
                        media_cache=media_cache,
                        client=client,
                        python_test_feasibility=state["test_feasibility_by_case"][cid],
                    )
                    usages[cid].append(u.to_dict())
                    traces[cid].append({"node": "write_narratives", "mode": "single_fallback", "attempt": 1})
                else:
                    traces[cid].append(
                        {"node": "write_narratives", "mode": "batch", "batch_id": state.get("batch_id", "")}
                    )
                narratives[cid] = narr
                rows[cid] = _assemble_row(
                    req, state["allocations_by_case"][cid], state["candidates_by_case"][cid], narr
                )

        return {
            "narratives_by_case": narratives,
            "output_rows_by_case": rows,
            "trace_events_by_case": traces,
            "per_case_usage": usages,
            "batch_usage": b_usages,
        }

    def verify_plans_node(state: CampaignBatchState) -> Dict[str, Any]:
        vers: Dict[str, VerificationResult] = {}
        traces = {k: list(v) for k, v in state["trace_events_by_case"].items()}
        for req in state["requests"]:
            cid = req["case_id"]
            v = verifier.verify_row(
                request=req,
                row=state["output_rows_by_case"][cid],
                bundle=state["bundles"][cid],
                rules=state["rules_by_case"][cid],
            )
            vers[cid] = v
            traces[cid].append(
                {"node": "verify_plans", "passed": v.passed, "errors": v.errors, "warnings": v.warnings}
            )
        return {"verifications_by_case": vers, "trace_events_by_case": traces}

    def retry_failed_cases_node(state: CampaignBatchState) -> Dict[str, Any]:
        narratives = dict(state["narratives_by_case"])
        rows = dict(state["output_rows_by_case"])
        retries = dict(state["retry_counts_by_case"])
        traces = {k: list(v) for k, v in state["trace_events_by_case"].items()}
        usages = {k: list(v) for k, v in state["per_case_usage"].items()}

        for req in state["requests"]:
            cid = req["case_id"]
            v = state["verifications_by_case"][cid]
            if v.passed or retries[cid] >= max_retries:
                continue
            retries[cid] += 1
            narr, u = write_plan_narrative(
                bundle=state["bundles"][cid],
                candidates=state["candidates_by_case"][cid],
                allocation_result=state["allocations_by_case"][cid],
                ab_summaries=state["ab_summaries_by_case"][cid],
                rules=state["rules_by_case"][cid],
                visual_verdicts=state["visual_verdicts_by_case"][cid],
                media_cache=media_cache,
                client=client,
                python_test_feasibility=state["test_feasibility_by_case"][cid],
                verifier_feedback=v.errors,
            )
            narratives[cid] = narr
            rows[cid] = _assemble_row(req, state["allocations_by_case"][cid], state["candidates_by_case"][cid], narr)
            usages[cid].append(u.to_dict())
            traces[cid].append({"node": "retry_failed_cases", "attempt": retries[cid] + 1})

        return {
            "narratives_by_case": narratives,
            "output_rows_by_case": rows,
            "retry_counts_by_case": retries,
            "trace_events_by_case": traces,
            "per_case_usage": usages,
            "round_num": state.get("round_num", 0) + 1,
        }

    def after_verify(state: CampaignBatchState) -> str:
        if state.get("round_num", 0) >= max_retries:
            return END
        any_retryable = any(
            (not v.passed) and state["retry_counts_by_case"].get(cid, 0) < max_retries
            for cid, v in state["verifications_by_case"].items()
        )
        return "retry_failed_cases" if any_retryable else END

    g = StateGraph(CampaignBatchState)
    g.add_node("harvest_evidence", harvest_evidence_node)
    g.add_node("route_cases", route_cases_node)
    g.add_node("extract_rules_and_vision", extract_rules_node)
    g.add_node("compute_and_allocate", compute_and_allocate_node)
    g.add_node("write_narratives", write_narratives_node)
    g.add_node("verify_plans", verify_plans_node)
    g.add_node("retry_failed_cases", retry_failed_cases_node)

    g.set_entry_point("harvest_evidence")
    g.add_edge("harvest_evidence", "route_cases")
    g.add_edge("route_cases", "extract_rules_and_vision")
    g.add_edge("extract_rules_and_vision", "compute_and_allocate")
    g.add_edge("compute_and_allocate", "write_narratives")
    g.add_edge("write_narratives", "verify_plans")
    g.add_conditional_edges(
        "verify_plans",
        after_verify,
        {END: END, "retry_failed_cases": "retry_failed_cases"},
    )
    g.add_edge("retry_failed_cases", "verify_plans")
    return g.compile()


def build_campaign_graph(
    dataset_dir: str,
    media_cache: Dict[str, Any],
    client: GeminiStructuredClient,
    max_retries: int = 2,
):
    """Single-case convenience wrapper around the exact same unified LangGraph StateGraph."""
    batch_app = build_campaign_batch_graph(
        dataset_dir=dataset_dir, media_cache=media_cache, client=client, max_retries=max_retries
    )

    class _SingleCaseAdapter:
        def invoke(self, inp: Dict[str, Any]) -> Dict[str, Any]:
            req = inp["request"]
            cid = req["case_id"]
            st = batch_app.invoke(
                {
                    "batch_id": f"single_{cid}",
                    "campaign_id": req["campaign_id"],
                    "requests": [req],
                }
            )
            return {
                "request": req,
                "bundle": st["bundles"][cid],
                "routing": st["routings"][cid],
                "rules": st["rules_by_case"][cid],
                "visual_verdicts": st["visual_verdicts_by_case"][cid],
                "candidates": st["candidates_by_case"][cid],
                "ab_summaries": st["ab_summaries_by_case"][cid],
                "allocation_result": st["allocations_by_case"][cid],
                "output_row": st["output_rows_by_case"][cid],
                "verification": st["verifications_by_case"][cid],
                "retry_count": st["retry_counts_by_case"][cid],
                "trace_events": st["trace_events_by_case"][cid],
                "token_usage": st["per_case_usage"][cid],
            }

    return _SingleCaseAdapter()
