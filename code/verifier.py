"""Independent deterministic verifier for campaign decision plans.

Explicitly checks:
1. Budget reconciliation (sum(allocation_usd) + unallocated_budget_usd == budget_usd).
2. Scope eligibility (eligible == 1) and scope max_spend_usd cap.
3. Active ad_limit max_spend_usd (using BOTH reported_on <= as_of AND effective_on <= as_of).
4. Active ad_limit remaining_capacity (0 blocks spend; positive capacity limits spend).
5. Secondary metric guardrail (confirmed and meets_limit == True for every allocated placement).
6. Primary metric validity (confirmed/projected and positive qualifying outcomes / net_value).
7. Cutoff compliance on evidence_refs_json (no cited source_id with reported_on > as_of).
8. Output JSON contract (arrays of objects, pending <-> null, no NaN/Inf, compact single-line).
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from data_loader import CaseBundle, DatasetLoader
from metrics import compute_case_candidates, evaluate_guardrail
from rule_extractor import parse_deterministic_rules
from schemas import ExtractedRules, VerificationResult


EXPLICIT_CREATIVE_ASK_RE = re.compile(
    r"\b(propose.*edit|opening-shot|creative edit|suggest one idea|new creative|copy experiment|"
    r"recommend a single opening|propose a clean next edit|propose a next edit)\b",
    re.I,
)
EXPLICIT_PROPOSED_TEST_RE = re.compile(
    r"\b(propose.*test|follow-up a/b|draft a controlled test|propose.*comparison|"
    r"propose a single opening-shot test|propose one follow-up)\b",
    re.I,
)
CONDITIONAL_TEST_RE = re.compile(r"\bonly if\b", re.I)


JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


class PlanVerifier:
    """Queries SQLite directly and verifies every hard constraint on a candidate plan."""

    def __init__(self, dataset_dir: str) -> None:
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.loader = DatasetLoader(dataset_dir)
        self._source_dates: Dict[str, Optional[str]] = self._build_source_date_index()

    def _build_source_date_index(self) -> Dict[str, Optional[str]]:
        """Map every known DB record ID to its reported_on date (or None if undated)."""
        idx: Dict[str, Optional[str]] = {}
        queries = [
            ("outcome_reports.sqlite", "SELECT report_id, reported_on FROM outcome_reports"),
            ("secondary_reports.sqlite", "SELECT report_id, reported_on FROM secondary_reports"),
            ("ad_limits.sqlite", "SELECT limit_id, reported_on FROM ad_limits"),
            ("ab_tests.sqlite", "SELECT DISTINCT comparison_id, reported_on FROM ab_tests"),
            ("video_segment_metrics.sqlite", "SELECT segment_report_id, reported_on FROM video_segment_metrics"),
            ("delivery_report.sqlite", "SELECT delivery_id, delivery_date FROM delivery_report"),
            ("case_scopes.sqlite", "SELECT scope_id, NULL FROM case_scopes"),
            ("ads.sqlite", "SELECT ad_id, NULL FROM ads"),
        ]
        for db_name, sql in queries:
            path = os.path.join(self.dataset_dir, db_name)
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                for rec_id, rep_date in conn.execute(sql).fetchall():
                    if rec_id not in idx or (rep_date and (idx[rec_id] is None or rep_date < idx[rec_id])):
                        idx[rec_id] = rep_date
            finally:
                conn.close()
        return idx

    def verify_row(
        self,
        request: Dict[str, Any],
        row: Dict[str, Any],
        bundle: Optional[CaseBundle] = None,
        rules: Optional[ExtractedRules] = None,
    ) -> VerificationResult:
        errors: List[str] = []
        warnings: List[str] = []

        case_id = request["case_id"]
        as_of = request["as_of"]
        budget_usd = float(request["budget_usd"])

        if row.get("case_id") != case_id:
            errors.append(f"case_id mismatch: expected {case_id}, got {row.get('case_id')}")

        # 1. Validate JSON columns format (compact single-line array of dicts)
        parsed: Dict[str, List[Dict[str, Any]]] = {}
        for col in JSON_COLUMNS:
            raw = row.get(col)
            if not isinstance(raw, str):
                errors.append(f"{col} is not a JSON string")
                parsed[col] = []
                continue
            if "\n" in raw or "\r" in raw:
                errors.append(f"{col} contains newline characters (must be single-line compact JSON)")
            try:
                val = json.loads(raw)
            except Exception as exc:
                errors.append(f"{col} invalid JSON: {exc}")
                parsed[col] = []
                continue
            if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
                errors.append(f"{col} must be a JSON array of objects")
                parsed[col] = []
                continue
            parsed[col] = val

        # 2. Budget reconciliation
        try:
            unalloc = float(row["unallocated_budget_usd"])
            if math.isnan(unalloc) or math.isinf(unalloc):
                raise ValueError("NaN/Inf")
        except Exception:
            errors.append(f"Invalid unallocated_budget_usd: {row.get('unallocated_budget_usd')}")
            unalloc = -1.0

        allocs = parsed["allocations_json"]
        total_alloc = 0.0
        scope_spend: Dict[str, float] = {}
        pair_spend: Dict[Tuple[str, str], float] = {}

        for entry in allocs:
            aid = entry.get("ad_variant_id")
            sid = (entry.get("scope") or {}).get("scope_id") if isinstance(entry.get("scope"), dict) else None
            amt = entry.get("allocation_usd")
            if not aid or not sid or amt is None:
                errors.append(f"Malformed allocation entry: {entry}")
                continue
            amt_f = float(amt)
            if amt_f <= 0:
                errors.append(f"Allocation must be > 0 for ({sid}, {aid}), got {amt_f}")
            total_alloc += amt_f
            scope_spend[sid] = scope_spend.get(sid, 0.0) + amt_f
            pair_spend[(sid, aid)] = pair_spend.get((sid, aid), 0.0) + amt_f

        if unalloc < -1e-6:
            errors.append(f"Negative unallocated_budget_usd: {unalloc}")
        if abs((total_alloc + unalloc) - budget_usd) > 1e-2:
            errors.append(
                f"Budget reconciliation failed: allocated ({total_alloc:.2f}) + "
                f"unallocated ({unalloc:.2f}) != budget ({budget_usd:.2f})"
            )

        # 3. Independently load DB evidence & recompute candidates
        case_bundle = bundle or self.loader.load_case(request)
        effective_rules = rules
        if effective_rules is None:
            effective_rules, _ = parse_deterministic_rules(case_bundle)
        candidates = compute_case_candidates(case_bundle, effective_rules)
        cand_map = {(c.scope_id, c.ad_id): c for c in candidates}
        scope_map = {s["scope_id"]: s for s in case_bundle.scopes}

        # Check scope eligibility and scope caps
        for sid, spent in scope_spend.items():
            sc = scope_map.get(sid)
            if sc is None:
                errors.append(f"Allocated scope {sid} does not belong to {case_id}")
                continue
            if sc.get("eligible") != 1:
                errors.append(f"Allocated ineligible scope {sid} (eligible={sc.get('eligible')})")
            if sc.get("max_spend_usd") is not None and spent > float(sc["max_spend_usd"]) + 1e-2:
                errors.append(
                    f"Scope cap exceeded on {sid}: allocated {spent:.2f} > max_spend_usd {sc['max_spend_usd']}"
                )

        # Check per-(scope, ad) caps, capacity, guardrail, primary validity
        combined_bundle_mode = bool(
            effective_rules
            and effective_rules.discrete_options
            and effective_rules.apply_secondary_limit_to_combined_rollout
        )
        if combined_bundle_mode and pair_spend:
            # Find an exact non-conflicting subset of discrete options matching pair_spend
            opts = effective_rules.discrete_options
            n_opts = len(opts)
            matched_legs = None
            for mask in range(1, 1 << n_opts):
                chosen = [opts[i] for i in range(n_opts) if mask & (1 << i)]
                chosen_ids = {o.option_id for o in chosen}
                if any(c_id in chosen_ids for o in chosen for c_id in o.conflicts_with):
                    continue
                subset_spend: Dict[Tuple[str, str], float] = {}
                legs_flat = []
                for o in chosen:
                    for lg in o.legs:
                        subset_spend[(lg.scope_id, lg.ad_id)] = subset_spend.get((lg.scope_id, lg.ad_id), 0.0) + lg.spend_usd
                        legs_flat.append(lg)
                if set(subset_spend.keys()) == set(pair_spend.keys()) and all(
                    abs(subset_spend[k] - pair_spend[k]) <= 1e-2 for k in pair_spend
                ):
                    matched_legs = legs_flat
                    break
            if matched_legs is None:
                errors.append(
                    "Allocated spend does not match any valid non-conflicting discrete option subset."
                )
            else:
                tot_num = sum(l.projected_sec_numerator for l in matched_legs)
                tot_den = sum(l.projected_sec_denominator for l in matched_legs)
                if tot_den > 0:
                    comb_pct = (tot_num / tot_den) * 100.0
                    if not evaluate_guardrail(
                        comb_pct,
                        request["secondary_operator"],
                        float(request["secondary_limit_pct"]),
                        "confirmed",
                    ):
                        errors.append(
                            f"Combined discrete bundle violates secondary guardrail: "
                            f"{comb_pct:.2f}% fails {request['secondary_operator']} {request['secondary_limit_pct']}%"
                        )

        for (sid, aid), spent in pair_spend.items():
            c = cand_map.get((sid, aid))
            if c is None:
                errors.append(f"Allocated ({sid}, {aid}) has no historical delivery evidence in {case_id}")
                continue

            # Active ad_limit cap (resolved via BOTH reported_on <= as_of and effective_on <= as_of)
            if c.active_limit is not None:
                lim_max = c.active_limit.get("max_spend_usd")
                if lim_max is not None and spent > float(lim_max) + 1e-2:
                    errors.append(
                        f"Active ad_limit ({c.active_limit['limit_id']}) exceeded on ({sid}, {aid}): "
                        f"allocated {spent:.2f} > max_spend_usd {lim_max}"
                    )
                rem_cap = c.active_limit.get("remaining_capacity")
                if rem_cap is not None and rem_cap <= 0:
                    errors.append(
                        f"Active ad_limit ({c.active_limit['limit_id']}) has remaining_capacity={rem_cap} on ({sid}, {aid})"
                    )
                if c.capacity_spend_cap_usd is not None and spent > c.capacity_spend_cap_usd + 1e-2:
                    errors.append(
                        f"Capacity spend cap exceeded on ({sid}, {aid}): "
                        f"allocated {spent:.2f} > capacity_cap {c.capacity_spend_cap_usd:.2f}"
                    )

            # Secondary metric guardrail check (per-leg unless combined discrete bundle mode governs rollout)
            if not combined_bundle_mode:
                if c.secondary.status != "confirmed":
                    errors.append(
                        f"Allocated ({sid}, {aid}) has non-confirmed secondary metric ({c.secondary.status})"
                    )
                elif c.secondary.meets_limit is not True:
                    errors.append(
                        f"Allocated ({sid}, {aid}) violates secondary guardrail: "
                        f"{c.secondary.name}={c.secondary.value}% fails {c.secondary.operator} {c.secondary.limit}%"
                    )

            # Primary metric check
            if c.primary.status not in ("confirmed", "projected") or c.primary.value is None:
                errors.append(
                    f"Allocated ({sid}, {aid}) has invalid primary metric status={c.primary.status}"
                )
            elif request["objective"] == "net_value" and c.primary.value <= 0:
                errors.append(
                    f"Allocated ({sid}, {aid}) has non-positive net_value={c.primary.value}"
                )

        # 4. Validate decision_metrics_json pending <-> null invariants
        for dm in parsed["decision_metrics_json"]:
            for part_name in ("primary", "secondary"):
                part = dm.get(part_name)
                if not isinstance(part, dict):
                    errors.append(f"decision_metrics_json missing {part_name} object: {dm}")
                    continue
                st = part.get("status")
                val = part.get("value")
                if st in ("pending", "unavailable") and val is not None:
                    errors.append(f"{part_name} has status={st} but non-null value={val}")
                if st == "confirmed" and val is None:
                    errors.append(f"{part_name} has status=confirmed but value=null")
                if part_name == "secondary":
                    ml = part.get("meets_limit")
                    if st in ("pending", "unavailable") and ml is not None:
                        errors.append(f"secondary has status={st} but meets_limit={ml} (must be null)")
                    if st == "confirmed" and ml is None:
                        errors.append(f"secondary has status=confirmed but meets_limit=null")

        # 5. Cutoff & existence check on evidence_refs_json, creative_recommendations_json, comparisons_json
        if not parsed["evidence_refs_json"]:
            errors.append("evidence_refs_json is empty (must cite at least one pre-cutoff source_id)")

        for ref in parsed["evidence_refs_json"]:
            src = ref.get("source_id")
            if not src:
                errors.append(f"evidence_refs_json entry missing source_id: {ref}")
                continue
            if src == case_id or src == request["campaign_id"]:
                continue
            if src in self._source_dates:
                rep_date = self._source_dates[src]
                if rep_date is not None and rep_date > as_of:
                    errors.append(
                        f"Cutoff violation in evidence_refs_json: {src} has date {rep_date} > as_of {as_of}"
                    )
            else:
                warnings.append(f"Unrecognized source_id in evidence_refs_json: {src}")

        for cr in parsed["creative_recommendations_json"]:
            src = cr.get("source_id")
            if src and src in self._source_dates:
                rep_date = self._source_dates[src]
                if rep_date is not None and rep_date > as_of:
                    errors.append(
                        f"Cutoff violation in creative_recommendations_json: {src} has date {rep_date} > as_of {as_of}"
                    )

        for cmp_item in parsed["comparisons_json"]:
            st = cmp_item.get("status")
            if st not in ("analyzed", "proposed"):
                errors.append(f"Invalid comparison status: {st}")
            for req_list in ("arms", "varied", "held_fixed"):
                val_list = cmp_item.get(req_list)
                if not isinstance(val_list, list) or len(val_list) == 0:
                    errors.append(f"Comparison missing non-empty list '{req_list}'")
            if st == "analyzed":
                cid_ref = cmp_item.get("comparison_id")
                if not cid_ref or cid_ref not in case_bundle.ab_tests:
                    errors.append(
                        f"Analyzed comparison_id '{cid_ref}' not found in pre-cutoff ab_tests for {case_id}"
                    )
                if not (cmp_item.get("finding") or "").strip():
                    errors.append("Analyzed comparison missing 'finding'")
            elif st == "proposed":
                if not (cmp_item.get("decision_rule") or "").strip():
                    errors.append("Proposed comparison missing 'decision_rule'")

        # 6. Check explicit unconditional creative / proposed A/B requests in question
        q_txt = request.get("question", "") or ""
        is_conditional = bool(CONDITIONAL_TEST_RE.search(q_txt))
        if not is_conditional:
            if EXPLICIT_CREATIVE_ASK_RE.search(q_txt) and not parsed["creative_recommendations_json"]:
                errors.append(
                    "Question explicitly asks for a creative edit/idea, but creative_recommendations_json is empty"
                )
            if EXPLICIT_PROPOSED_TEST_RE.search(q_txt) and not any(
                c.get("status") == "proposed" for c in parsed["comparisons_json"]
            ):
                errors.append(
                    "Question explicitly asks for a proposed A/B test, but comparisons_json has no status='proposed' entry"
                )

        return VerificationResult(passed=len(errors) == 0, errors=errors, warnings=warnings)
