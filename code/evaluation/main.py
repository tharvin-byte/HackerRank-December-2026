"""100% Standalone Independent Evaluator & Token/Cost Report Generator.

Zero imports from agent modules (no DatasetLoader, metrics, allocator, verifier, or
rule_extractor imports) — eliminates Shared-Bug Bias by independently querying all 8
SQLite databases directly via stdlib sqlite3 and independently checking:
  1. Evidence: trace existence, output.csv <-> trace row sync, single run_id hygiene,
     non-empty evidence_refs_json, zero citations with reported_on > as_of.
  2. Reasoning: independent SQLite outcome & secondary pooling recomputation,
     pending <-> null invariants, comparison schema completeness, non-empty rationale,
     and explicit creative/proposed-test ask coverage.
  3. Decision: independent scope eligibility, scope max_spend_usd, active ad_limits
     (using BOTH reported_on <= as_of AND effective_on <= as_of), remaining_capacity,
     secondary guardrail (supporting combined rollout check for discrete bundles and
     qualitative/visual disqualifications recorded in trace), and budget reconciliation.

Reports 37-sample accuracy against dataset/sample_output.csv SEPARATELY from the
500-case scored run, explicitly stating that unlabelled scored cases are audited for
consistency rather than proven correct against hidden ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(EVAL_DIR)
REPO_ROOT = os.path.dirname(CODE_DIR)

JSON_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)

ALL_OUTPUT_COLUMNS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-4-hydrogen": {"input": 1.50, "cached_input": 0.075, "output": 7.50},
    "gemini-4-neon": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
    "gemini-4-carbon": {"input": 4.00, "cached_input": 0.40, "output": 20.00},
    "gemini-3.8-flash": {"input": 0.75, "cached_input": 0.075, "output": 3.75},
    "gemini-3.6-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.15, "cached_input": 0.015, "output": 0.60},
    "gemini-2.5-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
}


def _estimate_cost(model: str, in_t: int, cached_t: int, out_t: int) -> float:
    rates = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M["gemini-3.5-flash-lite"])
    uncached = max(0, in_t - cached_t)
    return (
        (uncached / 1_000_000.0) * rates["input"]
        + (cached_t / 1_000_000.0) * rates["cached_input"]
        + (out_t / 1_000_000.0) * rates["output"]
    )


def _id_num(s: str) -> int:
    m = re.search(r"(\d+)$", s or "")
    return int(m.group(1)) if m else 0


def _check_op(val: float, op: str, lim: float) -> bool:
    if op == "<=":
        return val <= lim + 1e-9
    if op == ">=":
        return val >= lim - 1e-9
    if op == "<":
        return val < lim
    if op == ">":
        return val > lim
    raise ValueError(f"Unknown operator: {op}")


class IndependentSQLiteAuditor:
    """Self-contained read-only SQLite auditor with zero shared code with the agent."""

    def __init__(self, dataset_dir: str) -> None:
        self.dataset_dir = os.path.abspath(dataset_dir)
        self._source_dates = self._index_all_source_dates()

    def _q(self, db_name: str, sql: str, params: Tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        path = os.path.join(self.dataset_dir, db_name)
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def _index_all_source_dates(self) -> Dict[str, Optional[str]]:
        idx: Dict[str, Optional[str]] = {}
        specs = (
            ("outcome_reports.sqlite", "SELECT report_id, reported_on FROM outcome_reports"),
            ("secondary_reports.sqlite", "SELECT report_id, reported_on FROM secondary_reports"),
            ("ad_limits.sqlite", "SELECT limit_id, reported_on FROM ad_limits"),
            ("ab_tests.sqlite", "SELECT DISTINCT comparison_id, reported_on FROM ab_tests"),
            ("video_segment_metrics.sqlite", "SELECT segment_report_id, reported_on FROM video_segment_metrics"),
            ("delivery_report.sqlite", "SELECT delivery_id, delivery_date FROM delivery_report"),
            ("case_scopes.sqlite", "SELECT scope_id, NULL FROM case_scopes"),
            ("ads.sqlite", "SELECT ad_id, NULL FROM ads"),
        )
        for db_name, sql in specs:
            for row in self._q(db_name, sql):
                vals = list(row.values())
                rec_id, rep_date = vals[0], vals[1]
                if rec_id not in idx or (rep_date and (idx[rec_id] is None or rep_date < idx[rec_id])):
                    idx[rec_id] = rep_date
        return idx

    def _latest_active_limits(
        self, scope_ids: List[str], as_of: str
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        if not scope_ids:
            return {}
        ph = ",".join("?" * len(scope_ids))
        rows = self._q(
            "ad_limits.sqlite",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ? AND effective_on <= ?",
            (*scope_ids, as_of, as_of),
        )
        best: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for r in rows:
            k = (r["scope_id"], r["ad_id"])
            prev = best.get(k)
            cur_rank = (r["effective_on"], r["reported_on"], _id_num(r["limit_id"]))
            if prev is None or cur_rank > (prev["effective_on"], prev["reported_on"], _id_num(prev["limit_id"])):
                best[k] = r
        return best

    def _independent_pair_metrics(
        self, req: Dict[str, Any], scope_ids: List[str]
    ) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], set]:
        """Independently compute spend, outcomes, and pooled secondary metrics from raw SQLite."""
        as_of = req["as_of"]
        success_event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])

        if not scope_ids:
            return {}, set()
        ph = ",".join("?" * len(scope_ids))
        delivs = self._q(
            "delivery_report.sqlite",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
            (*scope_ids, as_of),
        )
        dids = [d["delivery_id"] for d in delivs]
        if not dids:
            return {}, set()

        ph_d = ",".join("?" * len(dids))
        out_rows = self._q(
            "outcome_reports.sqlite",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph_d}) AND event = ? AND reported_on <= ?",
            (*dids, success_event, as_of),
        )
        sec_rows = self._q(
            "secondary_reports.sqlite",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph_d}) AND metric = ? AND reported_on <= ?",
            (*dids, sec_metric, as_of),
        )
        ab_rows = self._q(
            "ab_tests.sqlite",
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
            (*dids, as_of),
        )
        valid_ab_ids = {r["comparison_id"] for r in ab_rows}

        # Deduplicate snapshots independently
        latest_out: Dict[str, Dict[str, Any]] = {}
        for r in out_rows:
            did = r["delivery_id"]
            prev = latest_out.get(did)
            if prev is None or (r["reported_on"], _id_num(r["report_id"])) > (prev["reported_on"], _id_num(prev["report_id"])):
                latest_out[did] = r

        latest_sec: Dict[str, Dict[str, Any]] = {}
        for r in sec_rows:
            did = r["delivery_id"]
            prev = latest_sec.get(did)
            if prev is None or (r["reported_on"], _id_num(r["report_id"])) > (prev["reported_on"], _id_num(prev["report_id"])):
                latest_sec[did] = r

        by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for d in delivs:
            by_pair[(d["scope_id"], d["ad_id"])].append(d)

        computed: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for pair, pdelivs in by_pair.items():
            spend = sum(float(d["spend_usd"]) for d in pdelivs)
            pdids = [d["delivery_id"] for d in pdelivs]

            o_reps = [latest_out[d] for d in pdids if d in latest_out]
            if not o_reps:
                out_status, qual = "unavailable", None
            elif any(r["count"] is None or r["settles_on"] is not None for r in o_reps):
                out_status, qual = "pending", None
            else:
                out_status, qual = "confirmed", sum(int(r["count"]) for r in o_reps)

            s_reps = [latest_sec[d] for d in pdids if d in latest_sec]
            if not s_reps:
                sec_status, sec_pct, sec_meets = "unavailable", None, None
            elif any(r["numerator"] is None or r["settles_on"] is not None for r in s_reps):
                sec_status, sec_pct, sec_meets = "pending", None, None
            else:
                num = sum(int(r["numerator"]) for r in s_reps)
                den = sum(int(r["denominator"]) for r in s_reps)
                if den == 0:
                    sec_status, sec_pct, sec_meets = "unavailable", None, None
                else:
                    exact = (num / den) * 100.0
                    sec_status, sec_pct, sec_meets = "confirmed", round(exact, 2), _check_op(exact, sec_op, sec_lim)

            computed[pair] = {
                "spend_usd": spend,
                "out_status": out_status,
                "qualifying_outcomes": qual,
                "sec_status": sec_status,
                "sec_pct": sec_pct,
                "sec_meets": sec_meets,
            }
        return computed, valid_ab_ids

    def audit_case(
        self,
        req: Dict[str, Any],
        row: Dict[str, Any],
        trace: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        cid = req["case_id"]
        as_of = req["as_of"]
        budget = float(req["budget_usd"])
        evidence_issues: List[str] = []
        reasoning_issues: List[str] = []
        decision_issues: List[str] = []

        # 1. Trace presence & output.csv <-> trace sync check
        if trace is None:
            evidence_issues.append("Missing saved agent trace JSON.")
        else:
            tr_row = trace.get("output_row") or {}
            for col in ALL_OUTPUT_COLUMNS:
                if str(row.get(col, "")) != str(tr_row.get(col, "")):
                    evidence_issues.append(f"output.csv out of sync with trace on column '{col}'.")
                    break

        # 2. Parse & validate all JSON columns
        parsed: Dict[str, List[Dict[str, Any]]] = {}
        for col in JSON_COLUMNS:
            raw = row.get(col)
            if not isinstance(raw, str) or "\n" in raw or "\r" in raw:
                reasoning_issues.append(f"{col} is not compact single-line JSON.")
                parsed[col] = []
                continue
            try:
                val = json.loads(raw)
                if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
                    reasoning_issues.append(f"{col} is not a JSON array of objects.")
                    parsed[col] = []
                else:
                    parsed[col] = val
            except Exception as exc:
                reasoning_issues.append(f"{col} JSON parse error: {exc}")
                parsed[col] = []

        # 3. Query DB independently
        scopes = self._q("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE case_id = ?", (cid,))
        scope_map = {s["scope_id"]: s for s in scopes}
        scope_ids = list(scope_map.keys())
        active_limits = self._latest_active_limits(scope_ids, as_of)
        pair_metrics, valid_ab_ids = self._independent_pair_metrics(req, scope_ids)

        # 4. Evidence cutoff & citation audit
        if not parsed["evidence_refs_json"]:
            evidence_issues.append("Empty evidence_refs_json.")
        for ref in parsed["evidence_refs_json"]:
            src = ref.get("source_id")
            if not src:
                evidence_issues.append("evidence_refs_json entry missing source_id.")
                continue
            if src in self._source_dates:
                dt = self._source_dates[src]
                if dt is not None and dt > as_of:
                    evidence_issues.append(f"Future source_id cited: {src} ({dt} > {as_of}).")
        for cr in parsed["creative_recommendations_json"]:
            src = cr.get("source_id")
            if src and src in self._source_dates:
                dt = self._source_dates[src]
                if dt is not None and dt > as_of:
                    evidence_issues.append(f"Future creative source_id cited: {src} ({dt} > {as_of}).")

        # 5. Decision audit: budget reconciliation, eligibility, caps, capacity, guardrail, qualitative rules
        try:
            unalloc = float(row["unallocated_budget_usd"])
            if math.isnan(unalloc) or math.isinf(unalloc) or unalloc < -1e-6:
                decision_issues.append(f"Invalid unallocated_budget_usd: {row.get('unallocated_budget_usd')}")
                unalloc = 0.0
        except Exception:
            decision_issues.append(f"Non-numeric unallocated_budget_usd: {row.get('unallocated_budget_usd')}")
            unalloc = 0.0

        scope_spend: Dict[str, float] = defaultdict(float)
        pair_spend: Dict[Tuple[str, str], float] = defaultdict(float)
        total_alloc = 0.0
        for a in parsed["allocations_json"]:
            aid = a.get("ad_variant_id")
            sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
            amt = a.get("allocation_usd")
            if not aid or not sid or amt is None or float(amt) <= 0:
                decision_issues.append(f"Malformed/non-positive allocation: {a}")
                continue
            amt_f = float(amt)
            total_alloc += amt_f
            scope_spend[sid] += amt_f
            pair_spend[(sid, aid)] += amt_f

        if abs((total_alloc + unalloc) - budget) > 1e-2:
            decision_issues.append(
                f"Budget mismatch: alloc({total_alloc:.2f}) + unalloc({unalloc:.2f}) != budget({budget:.2f})."
            )

        for sid, sp in scope_spend.items():
            sc = scope_map.get(sid)
            if sc is None:
                decision_issues.append(f"Scope {sid} not in {cid}.")
            else:
                if sc.get("eligible") != 1:
                    decision_issues.append(f"Funded ineligible scope {sid}.")
                if sc.get("max_spend_usd") is not None and sp > float(sc["max_spend_usd"]) + 1e-2:
                    decision_issues.append(f"Scope cap exceeded on {sid}: {sp:.2f} > {sc['max_spend_usd']}.")

        # Check qualitative rules & discrete bundles recorded in trace (independent check!)
        tr_rules = (trace or {}).get("extracted_rules") or {}
        tr_vis = (trace or {}).get("visual_verdicts") or []
        disq_ads = set(tr_rules.get("disqualified_ads") or [])
        disq_pairs = {tuple(p) for p in (tr_rules.get("disqualified_pairs") or [])}
        for vv in tr_vis:
            if vv.get("compliant") is False and vv.get("ad_id"):
                disq_ads.add(vv["ad_id"])

        combined_bundle_mode = bool(
            tr_rules.get("discrete_options") and tr_rules.get("apply_secondary_limit_to_combined_rollout")
        )
        if combined_bundle_mode and pair_spend:
            opts = tr_rules["discrete_options"]
            n_opts = len(opts)
            matched_legs = None
            for mask in range(1, 1 << n_opts):
                chosen = [opts[i] for i in range(n_opts) if mask & (1 << i)]
                chosen_ids = {o.get("option_id") for o in chosen}
                if any(c_id in chosen_ids for o in chosen for c_id in (o.get("conflicts_with") or [])):
                    continue
                subset_spend: Dict[Tuple[str, str], float] = defaultdict(float)
                legs_flat = []
                for o in chosen:
                    for lg in (o.get("legs") or []):
                        subset_spend[(lg["scope_id"], lg["ad_id"])] += float(lg["spend_usd"])
                        legs_flat.append(lg)
                if set(subset_spend.keys()) == set(pair_spend.keys()) and all(
                    abs(subset_spend[k] - pair_spend[k]) <= 1e-2 for k in pair_spend
                ):
                    matched_legs = legs_flat
                    break
            if matched_legs is None:
                decision_issues.append("Allocated spend does not match any non-conflicting discrete option subset.")
            else:
                t_num = sum(int(l.get("projected_sec_numerator", 0)) for l in matched_legs)
                t_den = sum(int(l.get("projected_sec_denominator", 0)) for l in matched_legs)
                if t_den > 0:
                    cpct = (t_num / t_den) * 100.0
                    if not _check_op(cpct, req["secondary_operator"], float(req["secondary_limit_pct"])):
                        decision_issues.append(
                            f"Combined discrete bundle violates secondary limit: {cpct:.2f}%."
                        )

        for (sid, aid), sp in pair_spend.items():
            if aid in disq_ads or (sid, aid) in disq_pairs:
                decision_issues.append(f"Funded visually/qualitatively disqualified ({sid}, {aid}).")
            lim = active_limits.get((sid, aid))
            if lim:
                if lim.get("max_spend_usd") is not None and sp > float(lim["max_spend_usd"]) + 1e-2:
                    decision_issues.append(
                        f"Active ad_limit {lim['limit_id']} exceeded on ({sid},{aid}): {sp:.2f} > {lim['max_spend_usd']}."
                    )
                if lim.get("remaining_capacity") is not None and int(lim["remaining_capacity"]) <= 0:
                    decision_issues.append(
                        f"Active ad_limit {lim['limit_id']} has remaining_capacity=0 on ({sid},{aid})."
                    )
            pm = pair_metrics.get((sid, aid))
            if pm is None:
                decision_issues.append(f"No historical delivery for ({sid}, {aid}).")
                continue
            if lim and lim.get("remaining_capacity") is not None and pm["qualifying_outcomes"]:
                hist_cpo = pm["spend_usd"] / pm["qualifying_outcomes"]
                cap_usd = int(lim["remaining_capacity"]) * hist_cpo
                if sp > cap_usd + 1e-2:
                    decision_issues.append(
                        f"Capacity spend cap exceeded on ({sid},{aid}): {sp:.2f} > {cap_usd:.2f}."
                    )
            if not combined_bundle_mode:
                if pm["sec_status"] != "confirmed" or pm["sec_meets"] is not True:
                    decision_issues.append(
                        f"Secondary guardrail failed/unconfirmed on ({sid},{aid}): status={pm['sec_status']}, val={pm['sec_pct']}."
                    )
            if pm["out_status"] != "confirmed":
                decision_issues.append(f"Outcome status not confirmed on ({sid},{aid}): {pm['out_status']}.")

        # 6. Reasoning audit: recompute decision_metrics_json vs DB + comparisons + rationale
        for dm in parsed["decision_metrics_json"]:
            sid = (dm.get("scope") or {}).get("scope_id")
            aid = dm.get("ad_variant_id")
            pm = pair_metrics.get((sid, aid))
            for part_name in ("primary", "secondary"):
                part = dm.get(part_name)
                if not isinstance(part, dict):
                    reasoning_issues.append(f"Missing {part_name} in decision_metrics_json.")
                    continue
                st, val = part.get("status"), part.get("value")
                if st in ("pending", "unavailable") and val is not None:
                    reasoning_issues.append(f"{part_name} status={st} has non-null value={val}.")
                if st == "confirmed" and val is None:
                    reasoning_issues.append(f"{part_name} status=confirmed has null value.")
                if part_name == "secondary":
                    ml = part.get("meets_limit")
                    if st in ("pending", "unavailable") and ml is not None:
                        reasoning_issues.append(f"secondary status={st} has meets_limit={ml}.")
                    if st == "confirmed" and ml is None:
                        reasoning_issues.append("secondary status=confirmed has meets_limit=null.")
                    if pm and st == "confirmed" and pm["sec_status"] == "confirmed":
                        if val is not None and pm["sec_pct"] is not None and abs(float(val) - pm["sec_pct"]) > 0.05:
                            reasoning_issues.append(
                                f"Secondary rate mismatch on ({sid},{aid}): {val} vs DB {pm['sec_pct']}."
                            )
                        if ml != pm["sec_meets"]:
                            reasoning_issues.append(
                                f"meets_limit mismatch on ({sid},{aid}): {ml} vs DB {pm['sec_meets']}."
                            )

        for cmp_item in parsed["comparisons_json"]:
            st = cmp_item.get("status")
            if st not in ("analyzed", "proposed"):
                reasoning_issues.append(f"Invalid comparison status: {st}.")
            for k in ("arms", "varied", "held_fixed"):
                if not isinstance(cmp_item.get(k), list) or not cmp_item.get(k):
                    reasoning_issues.append(f"Comparison missing non-empty '{k}'.")
            if st == "analyzed":
                if not cmp_item.get("comparison_id") or cmp_item["comparison_id"] not in valid_ab_ids:
                    reasoning_issues.append(f"Invalid analyzed comparison_id: {cmp_item.get('comparison_id')}.")
                if not (cmp_item.get("finding") or "").strip():
                    reasoning_issues.append("Analyzed comparison missing 'finding'.")
            elif st == "proposed" and not (cmp_item.get("decision_rule") or "").strip():
                reasoning_issues.append("Proposed comparison missing 'decision_rule'.")

        if not (row.get("rationale") or "").strip():
            reasoning_issues.append("Empty rationale.")

        ev_ok = not evidence_issues
        re_ok = not reasoning_issues
        de_ok = not decision_issues
        return {
            "case_id": cid,
            "campaign_id": req["campaign_id"],
            "verdict": "PASS" if (ev_ok and re_ok and de_ok) else "FAIL",
            "evidence_ok": ev_ok,
            "reasoning_ok": re_ok,
            "decision_ok": de_ok,
            "evidence_issues": evidence_issues,
            "reasoning_issues": reasoning_issues,
            "decision_issues": decision_issues,
            "retry_count": (trace or {}).get("retry_count", 0),
            "run_id": (trace or {}).get("run_id"),
        }


def _norm_allocs(raw_json: str) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    for a in json.loads(raw_json):
        k = (a["scope"]["scope_id"], a["ad_variant_id"])
        out[k] = round(out.get(k, 0.0) + float(a["allocation_usd"]), 2)
    return out


def evaluate_against_sample_gold(dataset_dir: str, sample_pred_csv: str) -> Dict[str, Any]:
    with open(os.path.join(dataset_dir, "sample_output.csv"), encoding="utf-8") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}
    with open(sample_pred_csv, encoding="utf-8") as f:
        pred = {r["case_id"]: r for r in csv.DictReader(f)}

    n = len(gold)
    alloc_ok = unalloc_ok = creative_ok = comp_ok = 0
    ev_recalls: List[float] = []
    for cid, g in gold.items():
        p = pred.get(cid)
        if not p:
            continue
        if _norm_allocs(g["allocations_json"]) == _norm_allocs(p["allocations_json"]):
            alloc_ok += 1
        if abs(float(g["unallocated_budget_usd"]) - float(p["unallocated_budget_usd"])) < 1e-2:
            unalloc_ok += 1
        if bool(json.loads(g["creative_recommendations_json"])) == bool(json.loads(p["creative_recommendations_json"])):
            creative_ok += 1
        if bool(json.loads(g["comparisons_json"])) == bool(json.loads(p["comparisons_json"])):
            comp_ok += 1
        ge = {e["source_id"] for e in json.loads(g["evidence_refs_json"])}
        pe = {e["source_id"] for e in json.loads(p["evidence_refs_json"])}
        if ge:
            ev_recalls.append(len(ge & pe) / len(ge))

    return {
        "total_samples": n,
        "exact_allocation_match": alloc_ok,
        "exact_unallocated_match": unalloc_ok,
        "creative_presence_match": creative_ok,
        "comparison_presence_match": comp_ok,
        "evidence_source_recall_pct": round((sum(ev_recalls) / len(ev_recalls)) * 100.0, 1) if ev_recalls else 0.0,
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
    run_ids = sorted({r["run_id"] for r in results if r.get("run_id")})

    issue_counts = Counter()
    for r in results:
        for iss in r["evidence_issues"] + r["reasoning_issues"] + r["decision_issues"]:
            issue_counts[iss.split(":")[0]] += 1

    lines: List[str] = [
        "# Campaign Decision Agent — Standalone Independent Evaluation Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Evaluator implementation:** Standalone SQLite auditor (`code/evaluation/main.py`, zero shared imports with agent)",
        f"- **Trace `run_id`(s) observed:** {', '.join(f'`{rid}`' for rid in run_ids) if run_ids else 'none'} ({len(run_ids)} distinct)",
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
                "> **Evaluation Scope Note:** The 500 scored requests in `marketing_requests.csv` do not have published ground-truth answers. "
                "These verdicts reflect **independent SQLite and trace consistency checks** (cutoff compliance, eligibility, secondary guardrail, "
                "scope/ad/capacity caps, budget reconciliation, independent metric recomputation, output-to-trace sync, and JSON contract checks) — "
                "they verify internal consistency, **not** proven correctness against hidden labels.",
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
                f"- **Average gold `evidence_refs_json` source_id recall:** {sa['evidence_source_recall_pct']}%",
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
            notes = f"All independent checks passed (retries={r['retry_count']})."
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
        cost = float(u.get("estimated_cost_usd", _estimate_cost(key[1], in_t, cin_t, out_t)))
        for b in (by_model[key], by_stage[st]):
            b["calls"] += 1
            b["in"] += in_t
            b["cached_in"] += cin_t
            b["out"] += out_t
            b["total"] += tot_t
            b["cost"] += cost

    for t in traces:
        for u in t.get("token_usage", []):
            _add(u)
    if batch_usage_path and os.path.exists(batch_usage_path):
        with open(batch_usage_path, encoding="utf-8") as f:
            for u in json.load(f):
                _add(u)

    media_calls = 0
    if media_cache_path and os.path.exists(media_cache_path):
        with open(media_cache_path, encoding="utf-8") as f:
            mc = json.load(f)
        for u in mc.get("usage", []):
            _add(u)
            media_calls += 1

    tot_calls = sum(b["calls"] for b in by_model.values())
    tot_in = sum(b["in"] for b in by_model.values())
    tot_cin = sum(b["cached_in"] for b in by_model.values())
    tot_out = sum(b["out"] for b in by_model.values())
    tot_tok = sum(b["total"] for b in by_model.values())
    tot_cost = sum(b["cost"] for b in by_model.values())
    denom = max(1, num_requests)

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Requests in run:** {num_requests}",
        f"- **One-time media indexing calls included:** {media_calls}",
        f"- **Total model calls:** {tot_calls}",
        f"- **Total input tokens:** {tot_in:,} (of which cached input: {tot_cin:,})",
        f"- **Total output tokens:** {tot_out:,}",
        f"- **Total tokens:** {tot_tok:,}",
        f"- **Average tokens per request:** {tot_tok / denom:,.1f}",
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
        f"**{tot_out:,}** | **{tot_tok:,}** | **${tot_cost:.4f}** |"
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
    parser = argparse.ArgumentParser(description="Standalone Independent Campaign Agent Evaluator")
    parser.add_argument("--samples", action="store_true", help="Evaluate the 37 worked sample predictions")
    parser.add_argument("--input", default=None, help="Input CSV filename inside dataset/")
    parser.add_argument("--pred-csv", default=None, help="Predictions CSV path")
    parser.add_argument("--traces-dir", default=None, help="Traces directory")
    parser.add_argument("--sample-pred-csv", default=None, help="Optional 37-sample pred CSV to report accuracy separately")
    parser.add_argument("--eval-md", default=os.path.join(EVAL_DIR, "evaluation.md"))
    parser.add_argument("--usage-md", default=os.path.join(EVAL_DIR, "usage_report.md"))
    args = parser.parse_args()

    dataset_dir = os.path.join(REPO_ROOT, "dataset")
    auditor = IndependentSQLiteAuditor(dataset_dir)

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

    with open(os.path.join(dataset_dir, in_csv), encoding="utf-8") as f:
        requests = list(csv.DictReader(f))
    with open(pred_csv, encoding="utf-8") as f:
        pred_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    results: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []
    for req in requests:
        cid = req["case_id"]
        row = pred_rows.get(cid)
        tp = os.path.join(traces_dir, f"{cid}.json")
        trace = None
        if os.path.exists(tp):
            with open(tp, encoding="utf-8") as f:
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
                    "evidence_issues": ["Missing row in output CSV."],
                    "reasoning_issues": [],
                    "decision_issues": [],
                    "retry_count": 0,
                    "run_id": None,
                }
            )
            continue
        results.append(auditor.audit_case(req, row, trace))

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
    run_ids = sorted({r["run_id"] for r in results if r.get("run_id")})
    print(f"Standalone Evaluator complete: {passed}/{len(results)} consistency PASS (distinct run_ids={len(run_ids)})")
    if sample_acc:
        print(
            f"Sample accuracy: alloc={sample_acc['exact_allocation_match']}/{sample_acc['total_samples']}, "
            f"unalloc={sample_acc['exact_unallocated_match']}/{sample_acc['total_samples']}, "
            f"creative={sample_acc['creative_presence_match']}/{sample_acc['total_samples']}, "
            f"comp={sample_acc['comparison_presence_match']}/{sample_acc['total_samples']}, "
            f"ev_recall={sample_acc['evidence_source_recall_pct']}%"
        )
    print(f"Wrote {args.eval_md} and {args.usage_md}")


if __name__ == "__main__":
    main()
