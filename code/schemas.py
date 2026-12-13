"""Data schemas for the HackerRank Orchestrate campaign decision agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AdContributionOverride:
    """Structured per-ad financial terms extracted from ad_limits.reason or question."""
    ad_id: str
    scope_id: Optional[str] = None
    contribution_per_outcome_usd: Optional[float] = None
    incentive_cost_per_outcome_usd: Optional[float] = None
    reservation_price_usd: Optional[float] = None
    source_id: Optional[str] = None


@dataclass
class DiscreteOptionLeg:
    """One (scope_id, ad_id, spend_usd) leg inside a fixed non-proratable booking option."""
    scope_id: str
    ad_id: str
    spend_usd: float
    projected_outcomes: float = 0.0
    projected_sec_numerator: int = 0
    projected_sec_denominator: int = 0


@dataclass
class DiscreteBookingOption:
    """Fixed non-proratable booking option (standalone or multi-market bundle)."""
    option_id: str
    legs: List[DiscreteOptionLeg]
    conflicts_with: List[str] = field(default_factory=list)


@dataclass
class ExtractedRules:
    """Structured rules extracted from question and active ad_limits.reason.

    Python consumes these rules deterministically; the LLM never computes allocations.
    """
    mutually_exclusive_reservations: bool = False
    floor_projected_outcomes: bool = False
    require_positive_net_value: bool = False
    discrete_options: List[DiscreteBookingOption] = field(default_factory=list)
    apply_secondary_limit_to_combined_rollout: bool = False
    disqualified_ads: List[str] = field(default_factory=list)
    disqualified_pairs: List[Tuple[str, str]] = field(default_factory=list)  # (scope_id, ad_id)
    spend_cap_overrides: Dict[Tuple[str, str], float] = field(default_factory=dict)
    contribution_overrides: List[AdContributionOverride] = field(default_factory=list)
    custom_unhandled_notes: List[str] = field(default_factory=list)


@dataclass
class ActiveLimitInfo:
    """Resolved ad_limit state for a (scope_id, ad_id) as of cutoff."""
    scope_id: str
    ad_id: str
    active_limit: Optional[Dict[str, Any]] = None
    superseded_limits: List[Dict[str, Any]] = field(default_factory=list)
    upcoming_limits: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class MetricValue:
    name: str
    value: Optional[float]
    unit: str
    status: str  # confirmed | pending | unavailable | partial_window | projected


@dataclass
class SecondaryMetricValue:
    name: str
    value: Optional[float]
    unit: str
    status: str
    operator: str
    limit: float
    meets_limit: Optional[bool]
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    window_days: Optional[int] = None
    settles_on: Optional[str] = None


@dataclass
class CandidateMetrics:
    """Deterministic computed metrics and effective caps for one (scope_id, ad_id)."""
    case_id: str
    scope_id: str
    ad_id: str
    scope: Dict[str, Any]
    delivery_ids: List[str]
    spend_usd: float
    qualifying_outcomes: Optional[int]
    primary: MetricValue
    secondary: SecondaryMetricValue
    efficiency_score: Optional[float]  # ranking key for divisible knapsack
    projected_outcomes: Optional[int] = None
    projected_net_value: Optional[float] = None
    reservation_price_usd: Optional[float] = None
    active_limit: Optional[Dict[str, Any]] = None
    upcoming_limits: List[Dict[str, Any]] = field(default_factory=list)
    effective_ad_cap_usd: Optional[float] = None
    remaining_capacity: Optional[int] = None
    capacity_spend_cap_usd: Optional[float] = None
    measurement_definitions: List[str] = field(default_factory=list)
    outcome_report_ids: List[str] = field(default_factory=list)
    secondary_report_ids: List[str] = field(default_factory=list)
    disqualification_reasons: List[str] = field(default_factory=list)
    unhandled_math_flags: List[str] = field(default_factory=list)

    def to_decision_metric_dict(self) -> Dict[str, Any]:
        primary_dict: Dict[str, Any] = {
            "name": self.primary.name,
            "unit": self.primary.unit,
            "value": self.primary.value,
            "status": self.primary.status,
        }
        sec_dict: Dict[str, Any] = {
            "name": self.secondary.name,
            "unit": self.secondary.unit,
            "value": self.secondary.value,
            "status": self.secondary.status,
            "limit": self.secondary.limit,
            "operator": self.secondary.operator,
            "meets_limit": self.secondary.meets_limit,
        }
        if self.secondary.numerator is not None and self.secondary.denominator is not None:
            sec_dict["numerator"] = self.secondary.numerator
            sec_dict["denominator"] = self.secondary.denominator
        out: Dict[str, Any] = {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "spend_usd": round(self.spend_usd, 2),
            "qualifying_outcomes": self.qualifying_outcomes,
            "primary": primary_dict,
            "secondary": sec_dict,
        }
        return out


@dataclass
class AllocationEntry:
    ad_variant_id: str
    scope_id: str
    allocation_usd: float

    def to_dict(self) -> Dict[str, Any]:
        amt: Any = int(self.allocation_usd) if float(self.allocation_usd).is_integer() else round(self.allocation_usd, 2)
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": amt,
        }


@dataclass
class AllocationResult:
    allocations: List[AllocationEntry]
    unallocated_budget_usd: float
    mode_used: str  # divisible_knapsack | mutually_exclusive_reservations | zero_budget
    notes: List[str] = field(default_factory=list)


@dataclass
class VerificationResult:
    passed: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
