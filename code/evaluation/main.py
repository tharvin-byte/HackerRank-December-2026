"""Independent evaluator & token/cost report generator for the campaign decision agent.

Design principles:
- Queries SQLite independently from scratch (never trusts agent state blindly).
- Reports 37-sample accuracy against dataset/sample_output.csv SEPARATELY from the
  500-case scored run.
- Explicitly states that the 500 scored cases are checked for evidence, metric, and
  constraint consistency against SQLite + agent traces, NOT proven correct against
  hidden ground truth.
- Generates:
    - code/evaluation/evaluation.md   (one verdict per case_id: Evidence / Reasoning / Decision)
    - code/evaluation/usage_report.md (provider/model call counts, token counts, averages, costs)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(EVAL_DIR)
REPO_ROOT = os.path.dirname(CODE_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from data_loader import DatasetLoader
from llm_client import estimate_cost_usd
from metrics import compute_case_candidates
from verifier import PlanVerifier


def _norm_allocs(raw_json: str) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    for a in json.loads(raw_json):
        k = (a["scope"]["scope_id"], a["ad_variant_id"])
        out[k] = round(out.get(k, 0.0) + float(a["allocation_usd"]), 2)
    return out


def evaluate_case_consistency(
    req: Dict[str, Any],
    row: Dict[str, Any],
    trace: Optional[Dict[str, Any]],
    verifier: PlanVerifier,
    loader: DatasetLoader,
) -> Dict[str, Any]:
    """Independently check Evidence, Reasoning, and Decision for one case_id."""
    ver = verifier.verify_row(req, row)
    evidence_issues: List[str] = []
    reasoning_issues: List[str] = []
    decision_issues: List[str] = []

    for err in ver.errors:
        low = err.lower()
        if "cutoff" in low or "source_id" in low or "evidence_refs" in low:
            evidence_issues.append(err)
        elif "decision_metrics" in low or "status=" in low or "json" in low:
            reasoning_issues.append(err)
        else:
            decision_issues.append(err)

    # Evidence checks: trace presence & non-empty citations
    ev_refs = json.loads(row["evidence_refs_json"]) if row.get("evidence_refs_json") else []
    if not ev_refs:
        evidence_issues.append("No evidence_refs_json citations provided.")
    if trace is None:
        evidence_issues.append("Missing saved agent trace JSON for this case_id.")

    # Reasoning checks: independent metric recomputation against SQLite
    bundle = loader.load_case(req)
    cands = compute_case_candidates(bundle)
    cand_map = {(c.scope_id, c.ad_id): c for c in cands}

    dms = json.loads(row["decision_metrics_json"]) if row.get("decision_metrics_json") else []
    for dm in dms:
        sid = (dm.get("scope") or {}).get("scope_id")
        aid = dm.get("ad_variant_id")
        c = cand_map.get((sid, aid))
        if c is None:
            reasoning_issues.append(f"decision_metrics cites unknown ({sid}, {aid}).")
            continue
        # Compare secondary rate when both are confirmed
        sec = dm.get("secondary") or {}
        if sec.get("status") == "confirmed" and c.secondary.status == "confirmed":
            if sec.get("value") is not None and c.secondary.value is not None:
                if abs(float(sec["value"]) - float(c.secondary.value)) > 0.05:
                    reasoning_issues.append(
                        f"Secondary rate mismatch on ({sid},{aid}): reported {sec['value']} vs DB {c.secondary.value}"
                    )
            if sec.get("meets_limit") != c.secondary.meets_limit:
                reasoning_issues.append(
                    f"meets_limit mismatch on ({sid},{aid}): reported {sec.get('meets_limit')} vs DB {c.secondary.meets_limit}"
                )

    # Check comparisons_json structure when present
    comps = json.loads(row["comparisons_json"]) if row.get("comparisons_json") else []
    for cmp_item in comps:
        st = cmp_item.get("status")
        if st not in ("analyzed", "proposed"):
            reasoning_issues.append(f"Invalid comparison status: {st}")
        for req_list in ("arms", "varied", "held_fixed"):
            if not isinstance(cmp_item.get(req_list), list) or len(cmp_item.get(req_list)) == 0:
                reasoning_issues.append(f"Comparison missing non-empty list '{req_list}'")
        if st == "analyzed" and not cmp_item.get("finding"):
            reasoning_issues.append("Analyzed comparison missing 'finding'")
        if st == "proposed" and not cmp_item.get("decision_rule"):
            reasoning_issues.append("Proposed comparison missing 'decision_rule'")

    # Check rationale non-empty
    if not (row.get("rationale") or "").strip():
        reasoning_issues.append("Empty rationale.")

    ev_pass = len(evidence_issues) == 0
    re_pass = len(reasoning_issues) == 0
    de_pass = len(decision_issues) == 0
    overall = "PASS" if (ev_pass and re_pass and de_pass) else "FAIL"

    return {
        "case_id": req["case_id"],
        "campaign_id": req["campaign_id"],
        "verdict": overall,
        "evidence_ok": ev_pass,
        "reasoning_ok": re_pass,
        "decision_ok": de_pass,
        "evidence_issues": evidence_issues,
        "reasoning_issues": reasoning_issues,
        "decision_issues": decision_issues,
        "warnings": ver.warnings,
        "retry_count": (trace or {}).get("retry_count", 0),
    }


def evaluate_against_sample_gold(
    dataset_dir: str,
    sample_pred_csv: str,
) -> Dict[str, Any]:
    """Compare sample predictions against dataset/sample_output.csv (ground-truth accuracy)."""
    with open(os.path.join(dataset_dir, "sample_output.csv"), encoding="utf-8") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}
    with open(sample_pred_csv, encoding="utf-8") as f:
        pred = {r["case_id"]: r for r in csv.DictReader(f)}

    n = len(gold)
    alloc_ok = 0
    unalloc_ok = 0
    creative_presence_ok = 0
    comp_presence_ok = 0
    mismatches: List[str] = []

    for cid, g in gold.items():
        p = pred.get(cid)
        if not p:
            mismatches.append(f"{cid}: missing from prediction CSV")
            continue
        if _norm_allocs(g["allocations_json"]) == _norm_allocs(p["allocations_json"]):
            alloc_ok += 1
        else:
            mismatches.append(f"{cid}: alloc pred={_norm_allocs(p['allocations_json'])} gold={_norm_allocs(g['allocations_json'])}")
        if abs(float(g["unallocated_budget_usd"]) - float(p["unallocated_budget_usd"])) < 1e-2:
            unalloc_ok += 1
        if bool(json.loads(g["creative_recommendations_json"])) == bool(json.loads(p["creative_recommendations_json"])):
            creative_presence_ok += 1
        if bool(json.loads(g["comparisons_json"])) == bool(json.loads(p["comparisons_json"])):
            comp_presence_ok += 1

    return {
        "total_samples": n,
        "exact_allocation_match": alloc_ok,
        "exact_unallocated_match": unalloc_ok,
        "creative_presence_match": creative_presence_ok,
        "comparison_presence_match": comp_presence_ok,
        "mismatches": mismatches,
    }


def write_evaluation_md(
    out_path: str,
    results: List[Dict[str, Any]],
    sample_accuracy: Optional[Dict[str, Any]],
    is_scored_run: bool,
) -> None:
    total = len(results)
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    ev_pass = sum(1 for r in results if r["evidence_ok"])
    re_pass = sum(1 for r in results if r["reasoning_ok"])
    de_pass = sum(1 for r in results if r["decision_ok"])
    issue_counts = Counter()
    for r in results:
        for iss in r["evidence_issues"] + r["reasoning_issues"] + r["decision_issues"]:
            issue_counts[iss.split(":")[0]] += 1

    lines: List[str] = [
        "# Campaign Decision Agent — Independent Evaluation Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Cases evaluated:** {total}",
        f"- **Overall consistency pass:** {passed} / {total}",
        f"- **Evidence pillar pass:** {ev_pass} / {total}",
        f"- **Reasoning pillar pass:** {re_pass} / {total}",
        f"- **Decision pillar pass:** {de_pass} / {total}",
        "",
    ]

    if is_scored_run:
        lines.extend(
            [
                "> **Evaluation Scope Note:** The 500 scored requests in `marketing_requests.csv` do not include published ground-truth answers. "
                "The verdicts below reflect **independent SQLite and trace consistency checks** (cutoff compliance, eligibility, secondary guardrail, "
                "all caps and capacity limits, budget reconciliation, metric recomputation, and JSON schema compliance) — they verify internal consistency, "
                "**not** ground-truth optimality on unlabelled scored cases.",
                "",
            ]
        )

    if sample_accuracy is not None:
        sa = sample_accuracy
        lines.extend(
            [
                "## Worked Sample Accuracy (37 Labelled Reference Cases — Reported Separately)",
                "",
                f"- **Exact `allocations_json` match vs. `sample_output.csv`:** {sa['exact_allocation_match']} / {sa['total_samples']}",
                f"- **Exact `unallocated_budget_usd` match:** {sa['exact_unallocated_match']} / {sa['total_samples']}",
                f"- **Creative recommendation presence match:** {sa['creative_presence_match']} / {sa['total_samples']}",
                f"- **A/B comparison presence match:** {sa['comparison_presence_match']} / {sa['total_samples']}",
                "",
            ]
        )

    if issue_counts:
        lines.extend(["## Failure Summary by Category", ""])
        for cat, cnt in issue_counts.most_common():
            lines.append(f"- `{cat}`: {cnt}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| `case_id` | Verdict | Evidence | Reasoning | Decision | Notes |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for r in results:
        notes = "; ".join(r["evidence_issues"] + r["reasoning_issues"] + r["decision_issues"])
        if not notes:
            notes = f"All checks passed (retries={r['retry_count']})."
        notes = notes.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{r['case_id']}` | **{r['verdict']}** | {'PASS' if r['evidence_ok'] else 'FAIL'} | "
            f"{'PASS' if r['reasoning_ok'] else 'FAIL'} | {'PASS' if r['decision_ok'] else 'FAIL'} | {notes} |"
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def write_usage_report_md(
    out_path: str,
    traces: List[Dict[str, Any]],
    num_requests: int,
    media_cache_path: Optional[str] = None,
    batch_usage_path: Optional[str] = None,
) -> None:
    """Aggregate exact calls, tokens, per-request averages, and estimated costs."""
    by_model: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "in": 0, "cached_in": 0, "out": 0, "total": 0, "cost": 0.0}
    )
    by_stage: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "in": 0, "cached_in": 0, "out": 0, "total": 0, "cost": 0.0}
    )

    def _add(u: Dict[str, Any]) -> None:
        key = (u.get("provider", "unknown"), u.get("model", "unknown"))
        st = u.get("stage", "unknown")
        in_t = int(u.get("input_tokens", 0))
        cin_t = int(u.get("cached_input_tokens", 0))
        out_t = int(u.get("output_tokens", 0))
        tot_t = int(u.get("total_tokens", in_t + out_t))
        cost = float(u.get("estimated_cost_usd", estimate_cost_usd(key[1], in_t, cin_t, out_t)))
        for bucket in (by_model[key], by_stage[st]):
            bucket["calls"] += 1
            bucket["in"] += in_t
            bucket["cached_in"] += cin_t
            bucket["out"] += out_t
            bucket["total"] += tot_t
            bucket["cost"] += cost

    for t in traces:
        for u in t.get("token_usage", []):
            _add(u)

    if batch_usage_path and os.path.exists(batch_usage_path):
        with open(batch_usage_path, encoding="utf-8") as f:
            for u in json.load(f):
                _add(u)

    media_calls_included = 0
    if media_cache_path and os.path.exists(media_cache_path):
        with open(media_cache_path, encoding="utf-8") as f:
            mc = json.load(f)
        for u in mc.get("usage", []):
            _add(u)
            media_calls_included += 1

    tot_calls = sum(b["calls"] for b in by_model.values())
    tot_in = sum(b["in"] for b in by_model.values())
    tot_cin = sum(b["cached_in"] for b in by_model.values())
    tot_out = sum(b["out"] for b in by_model.values())
    tot_tokens = sum(b["total"] for b in by_model.values())
    tot_cost = sum(b["cost"] for b in by_model.values())
    denom = max(1, num_requests)

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Requests in run:** {num_requests}",
        f"- **One-time media indexing calls included:** {media_calls_included}",
        f"- **Total model calls:** {tot_calls}",
        f"- **Total input tokens:** {tot_in:,} (of which cached input: {tot_cin:,})",
        f"- **Total output tokens:** {tot_out:,}",
        f"- **Total tokens:** {tot_tokens:,}",
        f"- **Average tokens per request:** {tot_tokens / denom:,.1f}",
        f"- **Estimated total cost (USD):** ${tot_cost:.4f}",
        f"- **Estimated cost per request (USD):** ${tot_cost / denom:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Cached Input | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (prov, mod), b in sorted(by_model.items()):
        lines.append(
            f"| {prov} | `{mod}` | {b['calls']} | {b['in']:,} | {b['cached_in']:,} | "
            f"{b['out']:,} | {b['total']:,} | ${b['cost']:.4f} |"
        )
    lines.append(
        f"| **TOTAL** | — | **{tot_calls}** | **{tot_in:,}** | **{tot_cin:,}** | "
        f"**{tot_out:,}** | **{tot_tokens:,}** | **${tot_cost:.4f}** |"
    )

    lines.extend(
        [
            "",
            "## Per-Stage Breakdown",
            "",
            "| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for st, b in sorted(by_stage.items()):
        lines.append(
            f"| `{st}` | {b['calls']} | {b['in']:,} | {b['out']:,} | {b['total']:,} | ${b['cost']:.4f} |"
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Campaign Agent Evaluator")
    parser.add_argument("--samples", action="store_true", help="Evaluate the 37 sample predictions")
    parser.add_argument("--input", default=None, help="Input CSV filename inside dataset/")
    parser.add_argument("--pred-csv", default=None, help="Predictions CSV path")
    parser.add_argument("--traces-dir", default=None, help="Traces directory")
    parser.add_argument("--sample-pred-csv", default=None, help="Optional 37-sample pred CSV to report accuracy separately")
    parser.add_argument("--eval-md", default=os.path.join(EVAL_DIR, "evaluation.md"))
    parser.add_argument("--usage-md", default=os.path.join(EVAL_DIR, "usage_report.md"))
    args = parser.parse_args()

    dataset_dir = os.path.join(REPO_ROOT, "dataset")
    loader = DatasetLoader(dataset_dir)
    verifier = PlanVerifier(dataset_dir)

    if args.samples:
        in_csv = args.input or "sample_marketing_requests.csv"
        pred_csv = args.pred_csv or os.path.join(CODE_DIR, "sample_pred.csv")
        traces_dir = args.traces_dir or os.path.join(CODE_DIR, "traces_sample")
        is_scored = False
    else:
        in_csv = args.input or "marketing_requests.csv"
        pred_csv = args.pred_csv or os.path.join(REPO_ROOT, "output.csv")
        traces_dir = args.traces_dir or os.path.join(CODE_DIR, "traces")
        is_scored = True

    requests = loader.load_requests(in_csv)
    with open(pred_csv, encoding="utf-8") as f:
        pred_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    results: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []
    for req in requests:
        cid = req["case_id"]
        row = pred_rows.get(cid)
        trace_path = os.path.join(traces_dir, f"{cid}.json")
        trace = None
        if os.path.exists(trace_path):
            with open(trace_path, encoding="utf-8") as f:
                trace = json.load(f)
            traces.append(trace)
        if row is None:
            results.append(
                {
                    "case_id": cid,
                    "campaign_id": req["campaign_id"],
                    "verdict": "FAIL",
                    "evidence_ok": False,
                    "reasoning_ok": False,
                    "decision_ok": False,
                    "evidence_issues": ["Missing row in output CSV"],
                    "reasoning_issues": [],
                    "decision_issues": [],
                    "warnings": [],
                    "retry_count": 0,
                }
            )
            continue
        results.append(evaluate_case_consistency(req, row, trace, verifier, loader))

    sample_acc = None
    if args.samples:
        sample_acc = evaluate_against_sample_gold(dataset_dir, pred_csv)
    elif args.sample_pred_csv and os.path.exists(args.sample_pred_csv):
        sample_acc = evaluate_against_sample_gold(dataset_dir, args.sample_pred_csv)

    write_evaluation_md(args.eval_md, results, sample_acc, is_scored_run=is_scored)
    write_usage_report_md(
        args.usage_md,
        traces,
        num_requests=len(requests),
        media_cache_path=os.path.join(CODE_DIR, "cache", "media_cache.json"),
        batch_usage_path=os.path.join(traces_dir, "_batch_usage.json"),
    )

    passed = sum(1 for r in results if r["verdict"] == "PASS")
    print(f"Evaluator complete: {passed}/{len(results)} consistency PASS")
    if sample_acc:
        print(
            f"Sample accuracy: alloc={sample_acc['exact_allocation_match']}/{sample_acc['total_samples']}, "
            f"unalloc={sample_acc['exact_unallocated_match']}/{sample_acc['total_samples']}, "
            f"creative_presence={sample_acc['creative_presence_match']}/{sample_acc['total_samples']}, "
            f"comp_presence={sample_acc['comparison_presence_match']}/{sample_acc['total_samples']}"
        )
    print(f"Wrote {args.eval_md} and {args.usage_md}")


if __name__ == "__main__":
    main()
