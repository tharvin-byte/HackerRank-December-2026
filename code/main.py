"""Main entrypoint for the HackerRank Orchestrate campaign decision agent.

Batched LangGraph execution:
- Groups requests by campaign_id and batches narrative/creative/comparison writing
  (default batch_size=6 cases per Gemini call) to cut API calls by ~5-6x while
  keeping Python 100% in control of SQL cutoffs, metrics, allocations, and verification.
- Defensive single-case LangGraph retry fallback: any case that fails PlanVerifier
  or is omitted from a batch automatically retries individually via graph.py.

Usage:
  python code/main.py --samples --fresh                      # 37 worked samples (~7-10 API calls)
  python code/main.py --fresh                                # Full 500 scored requests (~100-130 calls)
  python code/main.py --batch-size 1 --samples               # Force 1-by-1 single-case mode
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CODE_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from allocator import allocate_budget
from build_media_cache import build_media_cache, load_media_cache
from data_loader import DatasetLoader
from graph import _fmt_budget_num, build_campaign_graph
from llm_client import GeminiStructuredClient
from metrics import compute_ab_test_summaries, compute_case_candidates
from narrative_writer import write_campaign_narrative_batch, write_plan_narrative
from routing import classify_case_routing
from rule_extractor import extract_rules_and_verify_visuals
from verifier import PlanVerifier


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def compute_code_hash() -> str:
    h = hashlib.sha256()
    for fn in (
        "schemas.py",
        "data_loader.py",
        "metrics.py",
        "allocator.py",
        "verifier.py",
        "routing.py",
        "rule_extractor.py",
        "narrative_writer.py",
        "graph.py",
    ):
        p = os.path.join(CODE_DIR, fn)
        if os.path.exists(p):
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:12]


def write_output_csv(output_path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp = output_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r[col] for col in OUTPUT_COLUMNS})
    os.replace(tmp, output_path)


def _assemble_row(req: Dict[str, Any], alloc_res, candidates, narrative: Dict[str, Any]) -> Dict[str, Any]:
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


def _save_trace(trace_path: str, doc: Dict[str, Any]) -> None:
    tmp = trace_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    os.replace(tmp, trace_path)


def run_pipeline(
    *,
    input_csv: str,
    output_csv: str,
    traces_dir: str,
    model: Optional[str] = None,
    batch_size: int = 6,
    fresh: bool = False,
    rerun_failed_only: bool = False,
    limit: Optional[int] = None,
    skip_media_build: bool = False,
    max_retries: int = 2,
) -> Dict[str, Any]:
    dataset_dir = os.path.join(REPO_ROOT, "dataset")
    cache_path = os.path.join(CODE_DIR, "cache", "media_cache.json")
    os.makedirs(traces_dir, exist_ok=True)

    loader = DatasetLoader(dataset_dir)
    verifier = PlanVerifier(dataset_dir)
    requests = loader.load_requests(input_csv)
    if limit is not None:
        requests = requests[:limit]

    client = GeminiStructuredClient(model=model, repo_root=REPO_ROOT)

    if skip_media_build:
        media_cache = load_media_cache(cache_path)
    else:
        needed_campaigns = sorted({r["campaign_id"] for r in requests})
        needed_media = set()
        for cid in needed_campaigns:
            for a in loader._query(
                "ads.sqlite",
                "SELECT media_path FROM ads WHERE campaign_id = ? AND media_path != ''",
                (cid,),
            ):
                needed_media.add(a["media_path"])
        media_cache = build_media_cache(
            dataset_dir=dataset_dir,
            cache_path=cache_path,
            client=client,
            only_media_paths=sorted(needed_media),
        )

    code_hash = compute_code_hash()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]

    # Single-case compiled LangGraph app (used when batch_size == 1 or for single-case fallback)
    single_graph = build_campaign_graph(
        dataset_dir=dataset_dir,
        media_cache=media_cache,
        client=client,
        max_retries=max_retries,
    )

    completed: Dict[str, Dict[str, Any]] = {}
    batch_usage_log: List[Dict[str, Any]] = []
    batch_usage_path = os.path.join(traces_dir, "_batch_usage.json")
    if not fresh and os.path.exists(batch_usage_path):
        try:
            with open(batch_usage_path, encoding="utf-8") as f:
                batch_usage_log = json.load(f)
        except Exception:
            batch_usage_log = []

    # Separate cached vs pending requests
    pending_reqs: List[Dict[str, Any]] = []
    for req in requests:
        cid = req["case_id"]
        trace_path = os.path.join(traces_dir, f"{cid}.json")
        if not fresh and os.path.exists(trace_path):
            try:
                with open(trace_path, encoding="utf-8") as f:
                    saved = json.load(f)
                if rerun_failed_only:
                    # Re-verify saved row under updated verifier; only rerun if it fails!
                    v_check = verifier.verify_row(req, saved["output_row"])
                    if v_check.passed:
                        completed[cid] = saved
                        continue
                elif (
                    saved.get("code_hash") == code_hash
                    and saved.get("model") == client.model
                    and saved.get("verification", {}).get("passed") is True
                ):
                    completed[cid] = saved
                    continue
            except Exception:
                pass
        pending_reqs.append(req)

    print(
        f"Starting run_id={run_id} model={client.model} total={len(requests)} "
        f"cached={len(completed)} pending={len(pending_reqs)} batch_size={batch_size}",
        flush=True,
    )

    # Group pending requests by campaign_id into batches of size `batch_size`
    by_camp: Dict[str, List[Dict[str, Any]]] = {}
    for req in pending_reqs:
        by_camp.setdefault(req["campaign_id"], []).append(req)

    batches: List[Tuple[str, List[Dict[str, Any]]]] = []
    for camp_id, camp_reqs in sorted(by_camp.items()):
        for i in range(0, len(camp_reqs), max(1, batch_size)):
            batches.append((camp_id, camp_reqs[i : i + max(1, batch_size)]))

    for b_idx, (camp_id, batch_reqs) in enumerate(batches, start=1):
        # Single-case mode directly invokes LangGraph StateGraph
        if len(batch_reqs) == 1 and batch_size == 1:
            req = batch_reqs[0]
            cid = req["case_id"]
            st = single_graph.invoke({"request": req, "trace_events": [], "token_usage": []})
            ver = st["verification"]
            doc = {
                "run_id": run_id,
                "code_hash": code_hash,
                "model": client.model,
                "case_id": cid,
                "campaign_id": camp_id,
                "as_of": req["as_of"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "output_row": st["output_row"],
                "verification": {"passed": ver.passed, "errors": ver.errors, "warnings": ver.warnings},
                "retry_count": st.get("retry_count", 0),
                "trace_events": st.get("trace_events", []),
                "token_usage": st.get("token_usage", []),
            }
            _save_trace(os.path.join(traces_dir, f"{cid}.json"), doc)
            completed[cid] = doc
            print(f"[batch {b_idx}/{len(batches)}] {cid} -> {'PASS' if ver.passed else 'FAIL'}", flush=True)
            continue

        # Stages 1-4 (per case: deterministic harvest -> route -> deterministic/LLM rules -> Python allocate)
        ctxs: List[Dict[str, Any]] = []
        for req in batch_reqs:
            bundle = loader.load_case(req)
            rd = classify_case_routing(bundle)
            rules, vis_verdicts, rule_usages = extract_rules_and_verify_visuals(
                bundle=bundle,
                routing=rd,
                media_cache=media_cache,
                dataset_dir=dataset_dir,
                client=client,
            )
            cands = compute_case_candidates(bundle, rules)
            ab_sum = compute_ab_test_summaries(bundle)
            alloc_res = allocate_budget(
                budget_usd=float(req["budget_usd"]),
                objective=req["objective"],
                candidates=cands,
                rules=rules,
                secondary_operator=req["secondary_operator"],
                secondary_limit_pct=float(req["secondary_limit_pct"]),
            )
            ctxs.append(
                {
                    "req": req,
                    "bundle": bundle,
                    "routing": rd,
                    "rules": rules,
                    "visual_verdicts": vis_verdicts,
                    "candidates": cands,
                    "ab_summaries": ab_sum,
                    "allocation_result": alloc_res,
                    "per_case_usages": [u.to_dict() for u in rule_usages],
                }
            )

        # Stage 5 (batched narrative/creative/comparison writer for up to 6 cases in 1 Gemini call!)
        batch_id = f"{run_id}_b{b_idx:03d}"
        try:
            narratives_map, batch_usage = write_campaign_narrative_batch(
                case_contexts=ctxs,
                media_cache=media_cache,
                client=client,
            )
            bu_dict = batch_usage.to_dict()
            bu_dict["batch_id"] = batch_id
            bu_dict["campaign_id"] = camp_id
            bu_dict["case_ids"] = [c["req"]["case_id"] for c in ctxs]
            batch_usage_log.append(bu_dict)
            with open(batch_usage_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(batch_usage_log, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(f"  [batch {b_idx}/{len(batches)} {camp_id}] batch narrative failed ({exc}); falling back per-case", flush=True)
            narratives_map = {}

        # Stage 6 (per-case strict deterministic verification + defensive single-case retry fallback!)
        batch_pass = 0
        for ctx in ctxs:
            req = ctx["req"]
            cid = req["case_id"]
            narr = narratives_map.get(cid)
            per_case_usages = list(ctx["per_case_usages"])
            retry_count = 0
            trace_events = [
                {
                    "node": "harvest_and_route",
                    "as_of": req["as_of"],
                    "scopes": len(ctx["bundle"].scopes),
                    "deliveries": len(ctx["bundle"].deliveries),
                    "active_limits": sum(1 for v in ctx["bundle"].ad_limits.values() if v.active_limit),
                    "ab_tests": list(ctx["bundle"].ab_tests.keys()),
                    "routing": {
                        "vision": ctx["routing"].needs_vision,
                        "math": ctx["routing"].needs_custom_math,
                        "rules": ctx["routing"].needs_rule_extraction,
                        "ab": ctx["routing"].needs_ab_analysis,
                        "peer": ctx["routing"].needs_peer_check,
                    },
                },
                {
                    "node": "compute_and_allocate",
                    "mode_used": ctx["allocation_result"].mode_used,
                    "allocations": [a.to_dict() for a in ctx["allocation_result"].allocations],
                    "unallocated_budget_usd": ctx["allocation_result"].unallocated_budget_usd,
                    "visual_verdicts": ctx["visual_verdicts"],
                },
            ]

            if narr is None:
                # Omitted by batch -> single-case fallback
                narr, u_single = write_plan_narrative(
                    bundle=ctx["bundle"],
                    candidates=ctx["candidates"],
                    allocation_result=ctx["allocation_result"],
                    ab_summaries=ctx["ab_summaries"],
                    rules=ctx["rules"],
                    visual_verdicts=ctx["visual_verdicts"],
                    media_cache=media_cache,
                    client=client,
                )
                per_case_usages.append(u_single.to_dict())
                trace_events.append({"node": "write_narrative_single_fallback", "reason": "omitted_from_batch"})
            else:
                trace_events.append({"node": "write_narrative_batch", "batch_id": batch_id})

            row = _assemble_row(req, ctx["allocation_result"], ctx["candidates"], narr)
            ver = verifier.verify_row(req, row, bundle=ctx["bundle"], rules=ctx["rules"])

            while not ver.passed and retry_count < max_retries:
                retry_count += 1
                trace_events.append({"node": "verify_plan", "passed": False, "errors": ver.errors})
                narr, u_retry = write_plan_narrative(
                    bundle=ctx["bundle"],
                    candidates=ctx["candidates"],
                    allocation_result=ctx["allocation_result"],
                    ab_summaries=ctx["ab_summaries"],
                    rules=ctx["rules"],
                    visual_verdicts=ctx["visual_verdicts"],
                    media_cache=media_cache,
                    client=client,
                    verifier_feedback=ver.errors,
                )
                per_case_usages.append(u_retry.to_dict())
                row = _assemble_row(req, ctx["allocation_result"], ctx["candidates"], narr)
                ver = verifier.verify_row(req, row, bundle=ctx["bundle"], rules=ctx["rules"])

            trace_events.append(
                {"node": "verify_plan", "passed": ver.passed, "errors": ver.errors, "warnings": ver.warnings}
            )
            if ver.passed:
                batch_pass += 1

            doc = {
                "run_id": run_id,
                "code_hash": code_hash,
                "model": client.model,
                "case_id": cid,
                "campaign_id": camp_id,
                "as_of": req["as_of"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "batch_id": batch_id,
                "output_row": row,
                "verification": {"passed": ver.passed, "errors": ver.errors, "warnings": ver.warnings},
                "retry_count": retry_count,
                "trace_events": trace_events,
                "token_usage": per_case_usages,
            }
            _save_trace(os.path.join(traces_dir, f"{cid}.json"), doc)
            completed[cid] = doc

        print(
            f"[batch {b_idx}/{len(batches)}] {camp_id}: {batch_pass}/{len(ctxs)} PASS "
            f"(total done: {len(completed)}/{len(requests)})",
            flush=True,
        )

    ordered_rows = [completed[r["case_id"]]["output_row"] for r in requests]
    write_output_csv(output_csv, ordered_rows)

    failed_cases = sorted(
        cid for cid, d in completed.items() if not d["verification"]["passed"]
    )
    summary = {
        "run_id": run_id,
        "code_hash": code_hash,
        "model": client.model,
        "input_csv": input_csv,
        "output_csv": output_csv,
        "total_cases": len(requests),
        "verifier_passed": len(requests) - len(failed_cases),
        "verifier_failed": len(failed_cases),
        "failed_case_ids": failed_cases,
    }
    with open(os.path.join(traces_dir, "_run_summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nRun complete:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="HackerRank Orchestrate Campaign Decision Agent")
    parser.add_argument("--samples", action="store_true", help="Run on 37 worked sample requests")
    parser.add_argument("--input", default=None, help="Override input CSV filename inside dataset/")
    parser.add_argument("--output", default=None, help="Override output CSV path")
    parser.add_argument("--traces-dir", default=None, help="Override traces directory")
    parser.add_argument("--model", default=None, help="Override Gemini model name")
    parser.add_argument("--batch-size", type=int, default=6, help="Cases per campaign batch call (default 6)")
    parser.add_argument("--fresh", action="store_true", help="Ignore prior checkpoints and run cleanly")
    parser.add_argument("--rerun-failed", action="store_true", help="Re-verify saved traces under current verifier and rerun only failing cases")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N requests")
    parser.add_argument("--skip-media-build", action="store_true", help="Skip indexing missing media files")
    args = parser.parse_args()

    if args.samples:
        in_csv = args.input or "sample_marketing_requests.csv"
        out_csv = args.output or os.path.join(CODE_DIR, "sample_pred.csv")
        t_dir = args.traces_dir or os.path.join(CODE_DIR, "traces_sample")
    else:
        in_csv = args.input or "marketing_requests.csv"
        out_csv = args.output or os.path.join(REPO_ROOT, "output.csv")
        t_dir = args.traces_dir or os.path.join(CODE_DIR, "traces")

    run_pipeline(
        input_csv=in_csv,
        output_csv=out_csv,
        traces_dir=t_dir,
        model=args.model,
        batch_size=args.batch_size,
        fresh=args.fresh,
        rerun_failed_only=args.rerun_failed,
        limit=args.limit,
        skip_media_build=args.skip_media_build,
    )


if __name__ == "__main__":
    main()
