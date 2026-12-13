"""Phase 1 benchmark: test deterministic loader, metrics, allocator, verifier on 37 samples.

Also prints routing flags across 30 varied scored requests for manual inspection.
Strictly zero hardcoded case IDs or sample answers.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from typing import Any, Dict, List, Tuple

from allocator import allocate_budget
from data_loader import DatasetLoader
from metrics import compute_case_candidates
from routing import classify_case_routing
from verifier import PlanVerifier


def _norm_allocs(allocs: List[Dict[str, Any]]) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    for a in allocs:
        sid = a["scope"]["scope_id"]
        aid = a["ad_variant_id"]
        out[(sid, aid)] = round(out.get((sid, aid), 0.0) + float(a["allocation_usd"]), 2)
    return out


def _norm_dm_map(dms: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    return {(d["scope"]["scope_id"], d["ad_variant_id"]): d for d in dms}


def run_sample_benchmark(dataset_dir: str) -> None:
    loader = DatasetLoader(dataset_dir)
    verifier = PlanVerifier(dataset_dir)

    sample_reqs = loader.load_requests("sample_marketing_requests.csv")
    with open(os.path.join(dataset_dir, "sample_output.csv"), encoding="utf-8") as f:
        sample_outs = {r["case_id"]: r for r in csv.DictReader(f)}

    alloc_exact_pass = 0
    unalloc_exact_pass = 0
    metric_exact_pass = 0
    verifier_own_pass = 0
    verifier_gold_pass = 0
    failure_reasons = Counter()
    failures: List[str] = []

    for req in sample_reqs:
        cid = req["case_id"]
        gold = sample_outs[cid]
        bundle = loader.load_case(req)
        cands = compute_case_candidates(bundle)
        alloc_res = allocate_budget(float(req["budget_usd"]), req["objective"], cands)

        # Build minimal deterministic Phase 1 row for verifier check
        pred_allocs = [a.to_dict() for a in alloc_res.allocations]
        pred_dms = [c.to_decision_metric_dict() for c in cands]
        pred_row = {
            "case_id": cid,
            "allocations_json": json.dumps(pred_allocs, separators=(",", ":")),
            "unallocated_budget_usd": str(
                int(alloc_res.unallocated_budget_usd)
                if float(alloc_res.unallocated_budget_usd).is_integer()
                else round(alloc_res.unallocated_budget_usd, 2)
            ),
            "decision_metrics_json": json.dumps(pred_dms, separators=(",", ":")),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": "[]",
            "rationale": "",
        }

        v_own = verifier.verify_row(req, pred_row, bundle=bundle)
        if v_own.passed:
            verifier_own_pass += 1
        else:
            failure_reasons["own_verifier_fail"] += 1
            failures.append(f"{cid}: OWN VERIFIER FAIL -> {v_own.errors}")

        # Verify gold sample row as sanity check on verifier calibration
        v_gold = verifier.verify_row(req, gold, bundle=bundle)
        if v_gold.passed:
            verifier_gold_pass += 1
        else:
            failures.append(f"{cid}: GOLD VERIFIER DIFF -> {v_gold.errors}")

        # Compare allocations against gold
        gold_alloc_map = _norm_allocs(json.loads(gold["allocations_json"]))
        pred_alloc_map = _norm_allocs(pred_allocs)
        if gold_alloc_map == pred_alloc_map:
            alloc_exact_pass += 1
        else:
            failure_reasons["allocation_mismatch"] += 1
            failures.append(f"{cid}: ALLOC MISMATCH pred={pred_alloc_map} gold={gold_alloc_map}")

        # Compare unallocated budget
        gold_unalloc = round(float(gold["unallocated_budget_usd"]), 2)
        pred_unalloc = round(float(alloc_res.unallocated_budget_usd), 2)
        if abs(gold_unalloc - pred_unalloc) < 1e-2:
            unalloc_exact_pass += 1
        else:
            failure_reasons["unallocated_mismatch"] += 1

        # Compare primary & secondary values/statuses for all gold decision_metrics entries
        gold_dm = _norm_dm_map(json.loads(gold["decision_metrics_json"]))
        pred_dm = _norm_dm_map(pred_dms)
        dm_ok = True
        dm_diffs = []
        for k, g in gold_dm.items():
            p = pred_dm.get(k)
            if p is None:
                dm_ok = False
                dm_diffs.append(f"missing {k}")
                continue
            gp, pp = g["primary"], p["primary"]
            gs, ps = g["secondary"], p["secondary"]
            p_val_ok = (gp["value"] is None and pp["value"] is None) or (
                gp["value"] is not None
                and pp["value"] is not None
                and abs(float(gp["value"]) - float(pp["value"])) <= 0.02
            )
            s_val_ok = (gs["value"] is None and ps["value"] is None) or (
                gs["value"] is not None
                and ps["value"] is not None
                and abs(float(gs["value"]) - float(ps["value"])) <= 0.02
            )
            if not (
                p_val_ok
                and gp["status"] == pp["status"]
                and s_val_ok
                and gs["status"] == ps["status"]
                and gs["meets_limit"] == ps["meets_limit"]
            ):
                dm_ok = False
                dm_diffs.append(f"{k}: pred=({pp},{ps}) vs gold=({gp},{gs})")
        if dm_ok:
            metric_exact_pass += 1
        else:
            failure_reasons["metric_mismatch"] += 1
            failures.append(f"{cid}: METRIC DIFF -> {dm_diffs[:2]}")

    n = len(sample_reqs)
    print(f"=== PHASE 1 BENCHMARK ON {n} WORKED SAMPLES ===")
    print(f"  Exact allocation match:       {alloc_exact_pass}/{n}")
    print(f"  Exact unallocated_budget:     {unalloc_exact_pass}/{n}")
    print(f"  Exact decision_metrics match: {metric_exact_pass}/{n}")
    print(f"  Phase 1 plan verifier pass:   {verifier_own_pass}/{n}")
    print(f"  Gold sample verifier pass:    {verifier_gold_pass}/{n}")
    print(f"  Failure category counts:      {dict(failure_reasons)}")
    if failures:
        print("\n=== FAILURE DETAILS ===")
        for line in failures:
            print(" ", line)


def audit_routing_on_30_varied_requests(dataset_dir: str) -> None:
    """Select 30 varied scored requests across objectives, campaigns, and patterns and show flags."""
    loader = DatasetLoader(dataset_dir)
    reqs = loader.load_requests("marketing_requests.csv")

    # Deterministically pick 30 diverse requests: 1 per unique campaign (30 campaigns total!)
    seen_campaigns = set()
    varied: List[Dict[str, Any]] = []
    # Prefer picking varied objectives first across campaigns
    for obj in ("net_value", "max_confirmed_outcomes", "cost_per_outcome"):
        for r in reqs:
            if r["objective"] == obj and r["campaign_id"] not in seen_campaigns:
                seen_campaigns.add(r["campaign_id"])
                varied.append(r)
                if len(varied) == 30:
                    break
        if len(varied) == 30:
            break

    print(f"\n=== ROUTING AUDIT ON {len(varied)} VARIED SCORED REQUESTS (1 PER CAMPAIGN) ===")
    flag_totals = Counter()
    for r in varied:
        b = loader.load_case(r)
        rd = classify_case_routing(b)
        for k, v in (
            ("vision", rd.needs_vision),
            ("math", rd.needs_custom_math),
            ("rules", rd.needs_rule_extraction),
            ("ab", rd.needs_ab_analysis),
            ("peer", rd.needs_peer_check),
        ):
            if v:
                flag_totals[k] += 1
        flags_str = (
            f"V={int(rd.needs_vision)} M={int(rd.needs_custom_math)} "
            f"R={int(rd.needs_rule_extraction)} AB={int(rd.needs_ab_analysis)} P={int(rd.needs_peer_check)}"
        )
        print(
            f"  {r['case_id']:8s} | {r['campaign_id']:11s} | {r['objective']:22s} | {flags_str} | "
            f"Q={r['question'][:88]}"
        )
    print("  Totals across 30 varied requests:", dict(flag_totals))


if __name__ == "__main__":
    ds_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
    run_sample_benchmark(ds_dir)
    audit_routing_on_30_varied_requests(ds_dir)
