"""Fixed, tested deterministic math functions for campaign metrics and projections.

No arbitrary code execution / sandbox: every calculation is a fixed, unit-testable
function, and cases requiring math outside these functions are explicitly flagged.
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from data_loader import CaseBundle
from schemas import (
    AdContributionOverride,
    CandidateMetrics,
    ExtractedRules,
    MetricValue,
    SecondaryMetricValue,
)


def _parse_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def evaluate_guardrail(
    value: Optional[float],
    operator: str,
    limit: float,
    status: str,
) -> Optional[bool]:
    if status != "confirmed" or value is None:
        return None
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_pooled_secondary(
    delivery_ids: List[str],
    secondary_reports: Dict[str, Dict[str, Dict[str, Any]]],
    metric_name: str,
    operator: str,
    limit_pct: float,
) -> Tuple[SecondaryMetricValue, List[str]]:
    """Pool secondary metric across deliveries by summing raw numerators & denominators."""
    report_ids: List[str] = []
    rows: List[Dict[str, Any]] = []
    for did in delivery_ids:
        rep = secondary_reports.get(did, {}).get(metric_name)
        if rep is not None:
            rows.append(rep)
            report_ids.append(rep["report_id"])

    if not rows:
        return (
            SecondaryMetricValue(
                name=metric_name,
                value=None,
                unit="percent",
                status="unavailable",
                operator=operator,
                limit=limit_pct,
                meets_limit=None,
            ),
            report_ids,
        )

    pending_rows = [r for r in rows if r["numerator"] is None or r["settles_on"] is not None]
    if pending_rows:
        settle_dates = sorted({r["settles_on"] for r in pending_rows if r["settles_on"]})
        total_den = sum(r["denominator"] for r in rows if r["denominator"] is not None)
        return (
            SecondaryMetricValue(
                name=metric_name,
                value=None,
                unit="percent",
                status="pending",
                operator=operator,
                limit=limit_pct,
                meets_limit=None,
                numerator=None,
                denominator=total_den if total_den > 0 else None,
                window_days=rows[0].get("window_days"),
                settles_on=settle_dates[-1] if settle_dates else None,
            ),
            report_ids,
        )

    total_num = sum(int(r["numerator"]) for r in rows)
    total_den = sum(int(r["denominator"]) for r in rows)
    if total_den == 0:
        return (
            SecondaryMetricValue(
                name=metric_name,
                value=None,
                unit="percent",
                status="unavailable",
                operator=operator,
                limit=limit_pct,
                meets_limit=None,
                numerator=total_num,
                denominator=0,
                window_days=rows[0].get("window_days"),
            ),
            report_ids,
        )

    rate_pct = round((total_num / total_den) * 100.0, 2)
    # Evaluate exact unrounded ratio against limit to avoid borderline rounding errors
    exact_pct = (total_num / total_den) * 100.0
    meets = evaluate_guardrail(exact_pct, operator, limit_pct, "confirmed")
    return (
        SecondaryMetricValue(
            name=metric_name,
            value=rate_pct,
            unit="percent",
            status="confirmed",
            operator=operator,
            limit=limit_pct,
            meets_limit=meets,
            numerator=total_num,
            denominator=total_den,
            window_days=rows[0].get("window_days"),
        ),
        report_ids,
    )


def compute_projected_reservation_net_value(
    reservation_price_usd: float,
    historical_spend_usd: float,
    historical_outcomes: int,
    contribution_per_outcome_usd: float,
    incentive_cost_per_outcome_usd: float = 0.0,
    floor_outcomes: bool = True,
) -> Tuple[Optional[int], Optional[float]]:
    """Fixed, tested formula for full-budget reservation net value projection.

    projected_outcomes = floor(reservation_price * historical_outcomes / historical_spend)
    net_value = projected_outcomes * (contribution - incentive) - reservation_price
    """
    if historical_spend_usd <= 0:
        return None, None
    raw_proj = reservation_price_usd * (historical_outcomes / historical_spend_usd)
    proj_outcomes = math.floor(raw_proj + 1e-12) if floor_outcomes else round(raw_proj)
    net_val = round(
        proj_outcomes * (contribution_per_outcome_usd - incentive_cost_per_outcome_usd)
        - reservation_price_usd,
        2,
    )
    return proj_outcomes, net_val


def compute_test_feasibility(
    arm_cost_usd: float,
    num_arms: int,
    one_time_fee_usd: float,
    available_for_test_usd: float,
    as_of: Optional[str] = None,
    decision_deadline: Optional[str] = None,
    delivery_days: Optional[int] = None,
    reporting_window_days: Optional[int] = None,
    needed_per_arm: Optional[int] = None,
    available_per_arm: Optional[int] = None,
) -> Dict[str, Any]:
    """Fixed, tested formula for proposed A/B test budget, sample size, and deadline feasibility."""
    est_cost = round(arm_cost_usd * num_arms + one_time_fee_usd, 2)
    result: Dict[str, Any] = {
        "estimated_cost_usd": est_cost,
        "available_for_test_usd": round(available_for_test_usd, 2),
        "fits_budget": est_cost <= available_for_test_usd + 1e-9,
    }
    if needed_per_arm is not None and available_per_arm is not None:
        result["needed_per_arm"] = needed_per_arm
        result["available_per_arm"] = available_per_arm
        result["fits_sample_size"] = needed_per_arm <= available_per_arm
    if as_of and decision_deadline and delivery_days is not None and reporting_window_days is not None:
        start_d = date.fromisoformat(as_of)
        deadline_d = date.fromisoformat(decision_deadline)
        settle_d = start_d + timedelta(days=delivery_days + reporting_window_days)
        result["delivery_days"] = delivery_days
        result["reporting_window_days"] = reporting_window_days
        result["expected_settle_date"] = settle_d.isoformat()
        result["fits_deadline"] = settle_d <= deadline_d
    return result


_WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_int_or_word(tok: str) -> Optional[int]:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return _WORD_NUMS.get(t)


def _parse_month_day(text: str, default_year: int) -> Optional[str]:
    m_iso = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if m_iso:
        return m_iso.group(1)
    m_md = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
        r"jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\.?\s+(\d{1,2})\b",
        text,
        re.I,
    )
    if m_md:
        mon = _MONTH_MAP[m_md.group(1).lower()]
        day = int(m_md.group(2))
        return date(default_year, mon, day).isoformat()
    return None


def extract_and_compute_test_feasibility(
    bundle: CaseBundle,
    available_for_test_usd: float,
) -> Optional[Dict[str, Any]]:
    """Deterministically parse test pricing, pacing, and settlement dates from question + active limits.

    Calls compute_test_feasibility() so Python — not the LLM — performs all test budget
    and calendar settlement arithmetic whenever pricing/slot quotes are present.
    """
    req = bundle.request
    q = req.get("question", "") or ""
    active_texts = [
        info.active_limit["reason"]
        for info in bundle.ad_limits.values()
        if info.active_limit and info.active_limit.get("reason")
    ]
    combined = q + "\n" + "\n".join(active_texts)

    # 1. Per-arm media cost
    m_arm = re.search(
        r"\$(\d+(?:\.\d+)?)\s*(?:of media\s*)?(?:per arm|for each arm|each arm)",
        combined,
        re.I,
    )
    if not m_arm:
        m_arm = re.search(
            r"(?:media(?: floor)? is|experiment at|reserve.*?at)\s*\$(\d+(?:\.\d+)?)\s*(?:of media\s*)?(?:for each arm|per arm|each arm)",
            combined,
            re.I,
        )
    if not m_arm:
        return None

    arm_cost = float(m_arm.group(1))

    # 2. One-time setup/readout fee
    fee = 0.0
    if not re.search(r"no setup charge|without setup fee|\$0 setup", combined, re.I):
        m_fee = re.search(
            r"(?:setup|readout|one-time|production)(?:\s+\w+){0,3}\s+(?:is|of|at|fee(?:\s+of)?)\s*\$(\d+(?:\.\d+)?)",
            combined,
            re.I,
        )
        if not m_fee:
            m_fee = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:once|one-time|setup)", combined, re.I)
        if m_fee:
            fee = float(m_fee.group(1))

    # 3. Sample size & delivery pacing (if specified)
    needed = avail_arm = daily_cap = delivery_days = None
    m_need = re.search(r"(?:takes|book|needs?)\s+(\d+)\s+(?:unique|distinct|eligible)", combined, re.I)
    m_avail = re.search(r"(\d+)\s+available\s+per\s+arm", combined, re.I)
    m_daily = re.search(
        r"(?:(?:assign(?:ed)?|room to assign)\s+(\d+)\s+per\s+arm\s+(?:each|per)\s+day"
        r"|(\d+)\s+assigned\s+per\s+arm\s+(?:each|per)\s+day)",
        combined,
        re.I,
    )
    if m_need:
        needed = int(m_need.group(1))
    if m_avail:
        avail_arm = int(m_avail.group(1))
    if m_daily:
        daily_cap = int(m_daily.group(1) or m_daily.group(2))
    if needed is not None and daily_cap and daily_cap > 0:
        delivery_days = math.ceil(needed / daily_cap)
    else:
        m_dd = re.search(r"(\d+|one|two|three|four|five|six|seven)\s+days?\s+(?:of|to)\s+(?:run|deliver)", combined, re.I)
        if m_dd:
            delivery_days = _parse_int_or_word(m_dd.group(1))

    # 4. Review / reporting days after delivery
    review_days = None
    m_rev = re.search(
        r"allow\s+(\d+|one|two|three|four|five|six|seven)\s+days?\s+after\s+delivery",
        combined,
        re.I,
    )
    if m_rev:
        review_days = _parse_int_or_word(m_rev.group(1))

    # 5. Start date & target test deadline (if specified in text)
    base_year = int(req["as_of"][:4])
    start_date_str = req["as_of"]
    m_start = re.search(
        r"(?:begins|starts|slot is|opens on)\s+((?:20\d{2}-\d{2}-\d{2})|(?:[A-Za-z]+\.?\s+\d{1,2}))",
        combined,
        re.I,
    )
    if m_start:
        parsed_sd = _parse_month_day(m_start.group(1), base_year)
        if parsed_sd:
            start_date_str = parsed_sd

    target_deadline = None
    m_td = re.search(
        r"(?:by the|by|before the|before)\s+((?:20\d{2}-\d{2}-\d{2})|(?:(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\.?\s+\d{1,2}))\s*(?:readout|decision|deadline|cut|launch|review)?",
        q,
        re.I,
    )
    if m_td:
        target_deadline = _parse_month_day(m_td.group(1), base_year)

    res = compute_test_feasibility(
        arm_cost_usd=arm_cost,
        num_arms=2,
        one_time_fee_usd=fee,
        available_for_test_usd=available_for_test_usd,
        as_of=start_date_str,
        decision_deadline=target_deadline,
        delivery_days=delivery_days,
        reporting_window_days=review_days,
        needed_per_arm=needed,
        available_per_arm=avail_arm,
    )
    res["start_date"] = start_date_str
    if target_deadline:
        res["target_deadline"] = target_deadline
    return res


def _find_override(
    overrides: List[AdContributionOverride], scope_id: str, ad_id: str
) -> Optional[AdContributionOverride]:
    for ov in overrides:
        if ov.ad_id == ad_id and ov.scope_id == scope_id:
            return ov
    for ov in overrides:
        if ov.ad_id == ad_id and ov.scope_id is None:
            return ov
    return None


def compute_case_candidates(
    bundle: CaseBundle,
    rules: Optional[ExtractedRules] = None,
) -> List[CandidateMetrics]:
    """Deterministically compute primary, secondary, and effective cap metrics for every (scope, ad)."""
    rules = rules or ExtractedRules()
    req = bundle.request
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric_name = req["secondary_metric"]
    sec_operator = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"])
    req_outcome_val = _parse_float(req.get("outcome_value_usd"))
    req_incentive = _parse_float(req.get("incentive_cost_usd")) or 0.0
    budget_usd = float(req["budget_usd"])

    scope_map = {s["scope_id"]: s for s in bundle.scopes}

    # Group deliveries by (scope_id, ad_id)
    by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for d in bundle.deliveries:
        by_pair.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    candidates: List[CandidateMetrics] = []
    for (scope_id, ad_id), delivs in sorted(by_pair.items()):
        scope = scope_map[scope_id]
        dids = [d["delivery_id"] for d in delivs]
        total_spend = sum(float(d["spend_usd"]) for d in delivs)

        # Outcome aggregation for success_event
        out_rows = []
        out_ids = []
        m_defs: List[str] = []
        for did in dids:
            rep = bundle.outcome_reports.get(did, {}).get(success_event)
            if rep is not None:
                out_rows.append(rep)
                out_ids.append(rep["report_id"])
                if rep.get("measurement_definition"):
                    m_defs.append(rep["measurement_definition"])

        if not out_rows:
            qual_outcomes: Optional[int] = None
            out_status = "unavailable"
        elif any(r["count"] is None or r["settles_on"] is not None for r in out_rows):
            qual_outcomes = None
            out_status = "pending"
        else:
            qual_outcomes = sum(int(r["count"]) for r in out_rows)
            out_status = "confirmed"

        # Secondary metric pooling
        sec_val, sec_ids = compute_pooled_secondary(
            dids, bundle.secondary_reports, sec_metric_name, sec_operator, sec_limit
        )

        # Limit resolution (already filtered by BOTH reported_on <= as_of and effective_on <= as_of)
        lim_info = bundle.ad_limits.get((scope_id, ad_id))
        active_lim = lim_info.active_limit if lim_info else None
        upcoming_lims = lim_info.upcoming_limits if lim_info else []
        remaining_cap = active_lim["remaining_capacity"] if active_lim else None

        # Primary metric & ranking efficiency
        unhandled: List[str] = []
        efficiency: Optional[float] = None
        proj_outcomes: Optional[int] = None
        proj_net_val: Optional[float] = None
        res_price: Optional[float] = None
        ov = _find_override(rules.contribution_overrides, scope_id, ad_id)
        eff_val = (
            ov.contribution_per_outcome_usd
            if (ov and ov.contribution_per_outcome_usd is not None)
            else req_outcome_val
        )
        eff_inc = (
            ov.incentive_cost_per_outcome_usd
            if (ov and ov.incentive_cost_per_outcome_usd is not None)
            else req_incentive
        )

        if objective == "cost_per_outcome":
            if out_status == "confirmed" and qual_outcomes is not None and qual_outcomes > 0:
                cpo = round(total_spend / qual_outcomes, 2)
                primary = MetricValue("cost_per_outcome", cpo, "USD", "confirmed")
                efficiency = qual_outcomes / total_spend  # higher = cheaper per outcome
            elif out_status == "confirmed" and qual_outcomes == 0:
                primary = MetricValue("cost_per_outcome", None, "USD", "unavailable")
            else:
                primary = MetricValue("cost_per_outcome", None, "USD", out_status)

        elif objective == "max_confirmed_outcomes":
            if out_status == "confirmed" and qual_outcomes is not None:
                primary = MetricValue("max_confirmed_outcomes", float(qual_outcomes), "count", "confirmed")
                if qual_outcomes > 0 and total_spend > 0:
                    efficiency = qual_outcomes / total_spend
            else:
                primary = MetricValue("max_confirmed_outcomes", None, "count", out_status)

        elif objective == "net_value":
            if rules.mutually_exclusive_reservations:
                res_price = (
                    ov.reservation_price_usd
                    if (ov and ov.reservation_price_usd is not None)
                    else (
                        float(active_lim["max_spend_usd"])
                        if (active_lim and active_lim.get("max_spend_usd") is not None)
                        else budget_usd
                    )
                )
                if out_status == "confirmed" and qual_outcomes is not None and eff_val is not None:
                    proj_outcomes, proj_net_val = compute_projected_reservation_net_value(
                        reservation_price_usd=res_price,
                        historical_spend_usd=total_spend,
                        historical_outcomes=qual_outcomes,
                        contribution_per_outcome_usd=eff_val,
                        incentive_cost_per_outcome_usd=eff_inc,
                        floor_outcomes=rules.floor_projected_outcomes,
                    )
                    primary = MetricValue("net_value", proj_net_val, "USD", "projected")
                    efficiency = proj_net_val
                else:
                    if eff_val is None:
                        unhandled.append("missing_contribution_value_for_net_value")
                    primary = MetricValue("net_value", None, "USD", out_status if out_status != "confirmed" else "unavailable")
            else:
                if out_status == "confirmed" and qual_outcomes is not None and eff_val is not None:
                    nv = round(qual_outcomes * (eff_val - eff_inc) - total_spend, 2)
                    primary = MetricValue("net_value", nv, "USD", "confirmed")
                    if total_spend > 0:
                        efficiency = nv / total_spend  # net contribution per dollar of ad spend
                else:
                    if eff_val is None:
                        unhandled.append("missing_contribution_value_for_net_value")
                    primary = MetricValue("net_value", None, "USD", out_status if out_status != "confirmed" else "unavailable")
        else:
            unhandled.append(f"unknown_objective:{objective}")
            primary = MetricValue(objective, None, "unknown", "unavailable")

        # Effective ad-level spend cap (considering max_spend_usd, override, and remaining_capacity)
        ad_cap: Optional[float] = None
        if active_lim is not None and active_lim.get("max_spend_usd") is not None:
            ad_cap = float(active_lim["max_spend_usd"])
        if (scope_id, ad_id) in rules.spend_cap_overrides:
            ov_cap = float(rules.spend_cap_overrides[(scope_id, ad_id)])
            ad_cap = ov_cap if ad_cap is None else min(ad_cap, ov_cap)

        cap_spend_cap: Optional[float] = None
        if remaining_cap is not None:
            if remaining_cap == 0:
                cap_spend_cap = 0.0
            elif qual_outcomes is not None and qual_outcomes > 0 and total_spend > 0:
                hist_cpo = total_spend / qual_outcomes
                cap_spend_cap = round(remaining_cap * hist_cpo, 2)
            if cap_spend_cap is not None:
                ad_cap = cap_spend_cap if ad_cap is None else min(ad_cap, cap_spend_cap)

        # Disqualification reasons (all checked deterministically!)
        disq: List[str] = []
        if scope.get("eligible") != 1:
            disq.append("scope_ineligible")
        if scope.get("max_spend_usd") is not None and float(scope["max_spend_usd"]) <= 0:
            disq.append("scope_cap_zero")
        if ad_cap is not None and ad_cap <= 0:
            disq.append("ad_limit_cap_zero")
        if remaining_cap is not None and remaining_cap <= 0:
            disq.append("remaining_capacity_zero")
        if ad_id in rules.disqualified_ads or (scope_id, ad_id) in rules.disqualified_pairs:
            disq.append("disqualified_by_extracted_rule")
        if sec_val.status != "confirmed":
            disq.append(f"secondary_{sec_val.status}")
        elif sec_val.meets_limit is not True:
            disq.append("fails_secondary_guardrail")
        if primary.status not in ("confirmed", "projected") or primary.value is None:
            disq.append(f"primary_{primary.status}")
        elif objective == "net_value" and primary.value <= 0:
            disq.append("non_positive_net_value")
        elif objective in ("cost_per_outcome", "max_confirmed_outcomes") and (qual_outcomes is None or qual_outcomes <= 0):
            disq.append("zero_qualifying_outcomes")

        candidates.append(
            CandidateMetrics(
                case_id=req["case_id"],
                scope_id=scope_id,
                ad_id=ad_id,
                scope=scope,
                delivery_ids=dids,
                spend_usd=total_spend,
                qualifying_outcomes=qual_outcomes,
                primary=primary,
                secondary=sec_val,
                efficiency_score=efficiency,
                projected_outcomes=proj_outcomes,
                projected_net_value=proj_net_val,
                reservation_price_usd=res_price,
                active_limit=active_lim,
                upcoming_limits=upcoming_lims,
                effective_ad_cap_usd=ad_cap,
                remaining_capacity=remaining_cap,
                capacity_spend_cap_usd=cap_spend_cap,
                measurement_definitions=m_defs,
                outcome_report_ids=out_ids,
                secondary_report_ids=sec_ids,
                disqualification_reasons=disq,
                unhandled_math_flags=unhandled,
            )
        )

    return candidates


def compute_ab_test_summaries(
    bundle: CaseBundle,
) -> Dict[str, Dict[str, Any]]:
    """Deterministically pool metrics per arm for all completed A/B tests <= as_of."""
    req = bundle.request
    success_event = req["success_event"]
    sec_metric = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_lim = float(req["secondary_limit_pct"])
    deliv_map = {d["delivery_id"]: d for d in bundle.deliveries}

    summaries: Dict[str, Dict[str, Any]] = {}
    for comp_id, rows in bundle.ab_tests.items():
        arms: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            arms.setdefault(r["arm_id"], []).append(r)

        arm_stats = {}
        for arm_id, arm_rows in sorted(arms.items()):
            dids = [r["delivery_id"] for r in arm_rows]
            spend = sum(float(deliv_map[d]["spend_usd"]) for d in dids if d in deliv_map)
            ad_ids = sorted({deliv_map[d]["ad_id"] for d in dids if d in deliv_map})
            out_rows = [
                bundle.outcome_reports[d][success_event]
                for d in dids
                if d in bundle.outcome_reports and success_event in bundle.outcome_reports[d]
            ]
            if out_rows and all(r["count"] is not None for r in out_rows):
                outcomes: Optional[int] = sum(int(r["count"]) for r in out_rows)
                cpo = round(spend / outcomes, 2) if outcomes > 0 else None
            else:
                outcomes = None
                cpo = None

            sec_val, sec_ids = compute_pooled_secondary(
                dids, bundle.secondary_reports, sec_metric, sec_op, sec_lim
            )
            arm_stats[arm_id] = {
                "arm_id": arm_id,
                "delivery_ids": dids,
                "ad_ids": ad_ids,
                "spend_usd": round(spend, 2),
                "qualifying_outcomes": outcomes,
                "cost_per_outcome": cpo,
                "secondary_rate_pct": sec_val.value,
                "secondary_status": sec_val.status,
                "secondary_numerator": sec_val.numerator,
                "secondary_denominator": sec_val.denominator,
                "meets_limit": sec_val.meets_limit,
                "changed_element": arm_rows[0]["changed_element"],
                "held_fixed": arm_rows[0]["held_fixed"],
                "reported_on": arm_rows[0]["reported_on"],
                "secondary_report_ids": sec_ids,
            }
        summaries[comp_id] = {"comparison_id": comp_id, "arms": arm_stats}
    return summaries
