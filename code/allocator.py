"""Deterministic Python budget allocator.

Python — never the LLM — decides dollar allocations:
1. Removes disqualified candidates (ineligible scope, failed/pending secondary
   guardrail, non-positive primary/net_value, zero caps/capacity, extracted rule
   disqualifications).
2. Either:
   - Enumerates mutually exclusive full-budget reservations (choosing the single
     highest-value qualifying option, or [] if none is positive), OR
   - Ranks eligible candidates by objective efficiency and greedily fills up to
     all caps (request budget, scope max_spend_usd, active ad_limit max_spend_usd,
     and remaining_capacity spend cap).
3. Leaves all unsupported/capped dollars in unallocated_budget_usd.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from metrics import evaluate_guardrail
from schemas import (
    AllocationEntry,
    AllocationResult,
    CandidateMetrics,
    DiscreteBookingOption,
    ExtractedRules,
)


def _round_usd(val: float) -> float:
    rounded = round(val, 2)
    return 0.0 if abs(rounded) < 1e-9 else rounded


def allocate_discrete_bundles(
    budget_usd: float,
    options: List[DiscreteBookingOption],
    candidates: List[CandidateMetrics],
    secondary_operator: str,
    secondary_limit_pct: float,
    apply_combined_guardrail: bool = True,
) -> AllocationResult:
    """Exact 2^k enumeration over fixed non-proratable booking options/bundles.

    Checks: option conflicts, total budget, scope eligibility & caps, active ad caps,
    and combined (or per-leg) secondary metric guardrail. Maximizes total projected outcomes.
    """
    budget = _round_usd(float(budget_usd))
    scope_caps: Dict[str, float] = {}
    scope_eligible: Dict[str, bool] = {}
    ad_caps: Dict[Tuple[str, str], Optional[float]] = {}
    for c in candidates:
        scope_eligible[c.scope_id] = c.scope.get("eligible") == 1
        scope_caps[c.scope_id] = (
            float(c.scope["max_spend_usd"]) if c.scope.get("max_spend_usd") is not None else budget
        )
        ad_caps[(c.scope_id, c.ad_id)] = c.effective_ad_cap_usd

    n = len(options)
    if n > 16:
        raise ValueError(f"Too many discrete options ({n}) for exact enumeration")

    best_subset: List[DiscreteBookingOption] = []
    best_outcomes: float = -1.0
    best_spend: float = 0.0

    for mask in range(1, 1 << n):
        chosen = [options[i] for i in range(n) if (mask >> i) & 1]
        chosen_ids = {o.option_id for o in chosen}

        # Check pairwise conflicts
        conflict = False
        for o in chosen:
            if any(cid in chosen_ids for cid in o.conflicts_with):
                conflict = True
                break
        if conflict:
            continue

        # Aggregate spend per scope, per (scope, ad), and totals
        total_spend = 0.0
        total_outcomes = 0.0
        total_sec_num = 0
        total_sec_den = 0
        s_spend: Dict[str, float] = {}
        p_spend: Dict[Tuple[str, str], float] = {}
        invalid = False

        for o in chosen:
            for leg in o.legs:
                if not scope_eligible.get(leg.scope_id, False):
                    invalid = True
                    break
                total_spend += leg.spend_usd
                total_outcomes += leg.projected_outcomes
                total_sec_num += leg.projected_sec_numerator
                total_sec_den += leg.projected_sec_denominator
                s_spend[leg.scope_id] = s_spend.get(leg.scope_id, 0.0) + leg.spend_usd
                p_spend[(leg.scope_id, leg.ad_id)] = (
                    p_spend.get((leg.scope_id, leg.ad_id), 0.0) + leg.spend_usd
                )
            if invalid:
                break
        if invalid or total_spend > budget + 1e-9:
            continue

        # Check scope & ad caps
        for sid, sp in s_spend.items():
            if sp > scope_caps.get(sid, 0.0) + 1e-9:
                invalid = True
                break
        if invalid:
            continue
        for pair, sp in p_spend.items():
            acap = ad_caps.get(pair)
            if acap is not None and sp > acap + 1e-9:
                invalid = True
                break
        if invalid:
            continue

        # Check combined secondary guardrail
        if apply_combined_guardrail:
            if total_sec_den <= 0:
                continue
            comb_pct = (total_sec_num / total_sec_den) * 100.0
            if not evaluate_guardrail(comb_pct, secondary_operator, secondary_limit_pct, "confirmed"):
                continue

        if total_outcomes > best_outcomes + 1e-9 or (
            abs(total_outcomes - best_outcomes) <= 1e-9 and total_spend < best_spend - 1e-9
        ):
            best_outcomes = total_outcomes
            best_spend = total_spend
            best_subset = chosen

    if not best_subset:
        return AllocationResult(
            allocations=[],
            unallocated_budget_usd=budget,
            mode_used="discrete_bundles",
            notes=["No feasible discrete option subset satisfied budget, caps, and guardrail."],
        )

    merged: Dict[Tuple[str, str], float] = {}
    for o in best_subset:
        for leg in o.legs:
            merged[(leg.scope_id, leg.ad_id)] = _round_usd(
                merged.get((leg.scope_id, leg.ad_id), 0.0) + leg.spend_usd
            )
    allocs = [AllocationEntry(aid, sid, amt) for (sid, aid), amt in sorted(merged.items())]
    total_alloc = _round_usd(sum(a.allocation_usd for a in allocs))
    return AllocationResult(
        allocations=allocs,
        unallocated_budget_usd=_round_usd(budget - total_alloc),
        mode_used="discrete_bundles",
        notes=[
            f"Selected discrete option(s) {[o.option_id for o in best_subset]} "
            f"with projected outcomes={best_outcomes:.2f} and spend=${total_alloc:.2f}."
        ],
    )


def allocate_budget(
    budget_usd: float,
    objective: str,
    candidates: List[CandidateMetrics],
    rules: Optional[ExtractedRules] = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 100.0,
) -> AllocationResult:
    """Deterministically compute allocations and unallocated_budget_usd."""
    rules = rules or ExtractedRules()
    budget = _round_usd(float(budget_usd))

    if budget <= 0:
        return AllocationResult(
            allocations=[],
            unallocated_budget_usd=0.0,
            mode_used="zero_budget",
            notes=["Request budget_usd is 0; no rollout spend allocated."],
        )

    if rules.discrete_options:
        return allocate_discrete_bundles(
            budget_usd=budget,
            options=rules.discrete_options,
            candidates=candidates,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            apply_combined_guardrail=rules.apply_secondary_limit_to_combined_rollout,
        )

    eligible = [c for c in candidates if not c.disqualification_reasons]

    # Mode A: Mutually exclusive full-budget reservations (enumeration)
    if rules.mutually_exclusive_reservations:
        best_cand: Optional[CandidateMetrics] = None
        best_score: Optional[float] = None
        best_spend: float = 0.0

        for c in eligible:
            scope_cap = (
                float(c.scope["max_spend_usd"])
                if c.scope.get("max_spend_usd") is not None
                else budget
            )
            ad_cap = c.effective_ad_cap_usd if c.effective_ad_cap_usd is not None else budget
            price = c.reservation_price_usd if c.reservation_price_usd is not None else budget
            # Reservation must fit inside request budget, scope cap, and active ad cap
            if price <= 0 or price > budget + 1e-9 or price > scope_cap + 1e-9 or price > ad_cap + 1e-9:
                continue
            score = c.projected_net_value if objective == "net_value" else c.efficiency_score
            if score is None:
                continue
            if objective == "net_value" and score <= 0:
                continue
            if best_score is None or score > best_score + 1e-9 or (
                abs(score - best_score) <= 1e-9
                and (c.scope_id, c.ad_id) < (best_cand.scope_id, best_cand.ad_id)
            ):
                best_score = score
                best_cand = c
                best_spend = _round_usd(price)

        if best_cand is None:
            return AllocationResult(
                allocations=[],
                unallocated_budget_usd=budget,
                mode_used="mutually_exclusive_reservations",
                notes=["No eligible mutually exclusive reservation had positive qualifying value."],
            )
        return AllocationResult(
            allocations=[AllocationEntry(best_cand.ad_id, best_cand.scope_id, best_spend)],
            unallocated_budget_usd=_round_usd(budget - best_spend),
            mode_used="mutually_exclusive_reservations",
            notes=[
                f"Enumerated {len(eligible)} eligible reservation(s); selected "
                f"{best_cand.ad_id} in {best_cand.scope_id} (${best_spend})."
            ],
        )

    # Mode B: Divisible greedy allocation respecting every scope, ad, and capacity cap
    # Rank descending by efficiency_score (outcomes/$ for cost_per_outcome &
    # max_confirmed_outcomes; net_value/$ for net_value).
    rankable = [c for c in eligible if c.efficiency_score is not None and c.efficiency_score > 0]
    rankable.sort(
        key=lambda c: (
            -(c.efficiency_score or 0.0),
            -(c.primary.value or 0.0) if objective != "cost_per_outcome" else (c.primary.value or 1e18),
            c.scope_id,
            c.ad_id,
        )
    )

    scope_remaining: Dict[str, float] = {}
    for c in candidates:
        sid = c.scope_id
        if sid not in scope_remaining:
            if c.scope.get("eligible") != 1:
                scope_remaining[sid] = 0.0
            elif c.scope.get("max_spend_usd") is not None:
                scope_remaining[sid] = _round_usd(float(c.scope["max_spend_usd"]))
            else:
                scope_remaining[sid] = budget

    remaining_budget = budget
    allocs: List[AllocationEntry] = []

    for c in rankable:
        if remaining_budget <= 1e-9:
            break
        s_rem = scope_remaining.get(c.scope_id, 0.0)
        if s_rem <= 1e-9:
            continue
        ad_cap = c.effective_ad_cap_usd if c.effective_ad_cap_usd is not None else remaining_budget
        if ad_cap <= 1e-9:
            continue
        take = _round_usd(min(remaining_budget, s_rem, ad_cap))
        if take <= 1e-9:
            continue
        allocs.append(AllocationEntry(c.ad_id, c.scope_id, take))
        remaining_budget = _round_usd(remaining_budget - take)
        scope_remaining[c.scope_id] = _round_usd(s_rem - take)

    return AllocationResult(
        allocations=allocs,
        unallocated_budget_usd=_round_usd(remaining_budget),
        mode_used="divisible_knapsack",
        notes=[f"Ranked {len(rankable)} eligible candidate(s); allocated ${budget - remaining_budget:.2f} of ${budget:.2f}."],
    )
