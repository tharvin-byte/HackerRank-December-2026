"""Main entrypoint for the HackerRank Orchestrate campaign decision agent.

Single canonical execution path:
- EVERY batch (batch_size=1 or batch_size=6) executes through the unified LangGraph
  StateGraph in code/graph.py (`build_campaign_batch_graph`). Zero dual code paths.
- `--fresh` clears stale traces and _batch_usage.json before starting so all 500
  traces, output.csv, evaluation.md, and usage_report.md belong to ONE run_id.

Usage:
  python code/main.py --samples --fresh                      # 37 worked samples
  python code/main.py --fresh                                # Full 500 scored requests -> output.csv
  python code/main.py --skip-media-build                     # Resume interrupted run from checkpoints
"""

from __future__ import annotations

import argparse
import csv
import glob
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

from build_media_cache import build_media_cache, load_media_cache
from data_loader import DatasetLoader
from graph import _serialize_rules, build_campaign_batch_graph
from llm_client import GeminiStructuredClient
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


def _save_json_atomic(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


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

    # Clean stale traces when --fresh so all traces and reports strictly share ONE run_id
    if fresh:
        for old in glob.glob(os.path.join(traces_dir, "*.json")):
            os.remove(old)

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

    # Single unified LangGraph app for ALL batch sizes (1..N)
    batch_graph = build_campaign_batch_graph(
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

    pending_reqs: List[Dict[str, Any]] = []
    for req in requests:
        cid = req["case_id"]
        trace_path = os.path.join(traces_dir, f"{cid}.json")
        if not fresh and os.path.exists(trace_path):
            try:
                with open(trace_path, encoding="utf-8") as f:
                    saved = json.load(f)
                if rerun_failed_only:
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
        f"Starting run_id={run_id} code_hash={code_hash} model={client.model} "
        f"total={len(requests)} cached={len(completed)} pending={len(pending_reqs)} batch_size={batch_size}",
        flush=True,
    )

    by_camp: Dict[str, List[Dict[str, Any]]] = {}
    for req in pending_reqs:
        by_camp.setdefault(req["campaign_id"], []).append(req)

    batches: List[Tuple[str, List[Dict[str, Any]]]] = []
    for camp_id, camp_reqs in sorted(by_camp.items()):
        for i in range(0, len(camp_reqs), max(1, batch_size)):
            batches.append((camp_id, camp_reqs[i : i + max(1, batch_size)]))

    for b_idx, (camp_id, batch_reqs) in enumerate(batches, start=1):
        batch_id = f"{run_id}_b{b_idx:03d}"
        st = batch_graph.invoke(
            {
                "batch_id": batch_id,
                "campaign_id": camp_id,
                "requests": batch_reqs,
            }
        )

        if st.get("batch_usage"):
            batch_usage_log.extend(st["batch_usage"])
            _save_json_atomic(batch_usage_path, batch_usage_log)

        batch_pass = 0
        for req in batch_reqs:
            cid = req["case_id"]
            ver = st["verifications_by_case"][cid]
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
                "extracted_rules": _serialize_rules(st["rules_by_case"][cid]),
                "visual_verdicts": st["visual_verdicts_by_case"][cid],
                "python_test_feasibility": st["test_feasibility_by_case"][cid],
                "output_row": st["output_rows_by_case"][cid],
                "verification": {"passed": ver.passed, "errors": ver.errors, "warnings": ver.warnings},
                "retry_count": st["retry_counts_by_case"][cid],
                "trace_events": st["trace_events_by_case"][cid],
                "token_usage": st["per_case_usage"][cid],
            }
            _save_json_atomic(os.path.join(traces_dir, f"{cid}.json"), doc)
            completed[cid] = doc

        print(
            f"[batch {b_idx}/{len(batches)}] {camp_id}: {batch_pass}/{len(batch_reqs)} PASS "
            f"(total done: {len(completed)}/{len(requests)})",
            flush=True,
        )

    ordered_rows = [completed[r["case_id"]]["output_row"] for r in requests]
    write_output_csv(output_csv, ordered_rows)

    failed_cases = sorted(cid for cid, d in completed.items() if not d["verification"]["passed"])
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
    _save_json_atomic(os.path.join(traces_dir, "_run_summary.json"), summary)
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
    parser.add_argument("--fresh", action="store_true", help="Clear old traces and run all cases cleanly under one run_id")
    parser.add_argument("--rerun-failed", action="store_true", help="Rerun only traces failing current verifier")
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
