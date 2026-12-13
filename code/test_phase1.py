"""Unit tests for Phase 1 deterministic core (loader, metrics, allocator, verifier).

Tests positive paths AND negative violation cases (proving verifier rejects bad plans).
"""

from __future__ import annotations

import json
import os
import unittest

from allocator import allocate_budget
from data_loader import DatasetLoader
from metrics import (
    compute_case_candidates,
    compute_projected_reservation_net_value,
    compute_test_feasibility,
)
from schemas import (
    AdContributionOverride,
    DiscreteBookingOption,
    DiscreteOptionLeg,
    ExtractedRules,
)
from verifier import PlanVerifier


DATASET_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset"
)


class TestPhase1DeterministicCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.loader = DatasetLoader(DATASET_DIR)
        cls.verifier = PlanVerifier(DATASET_DIR)
        cls.sample_reqs = {
            r["case_id"]: r for r in cls.loader.load_requests("sample_marketing_requests.csv")
        }
        cls.scored_reqs = {
            r["case_id"]: r for r in cls.loader.load_requests("marketing_requests.csv")
        }

    def test_strict_as_of_cutoff_blocks_future_reports(self) -> None:
        # Verify loader never returns reported_on > as_of on any sample or scored case
        for req in list(self.sample_reqs.values()) + list(self.scored_reqs.values())[:50]:
            as_of = req["as_of"]
            b = self.loader.load_case(req)
            for evs in b.outcome_reports.values():
                for rep in evs.values():
                    self.assertLessEqual(rep["reported_on"], as_of)
            for mets in b.secondary_reports.values():
                for rep in mets.values():
                    self.assertLessEqual(rep["reported_on"], as_of)
            for lim in b.ad_limits.values():
                if lim.active_limit:
                    self.assertLessEqual(lim.active_limit["reported_on"], as_of)
                    self.assertLessEqual(lim.active_limit["effective_on"], as_of)
                for up in lim.upcoming_limits:
                    self.assertLessEqual(up["reported_on"], as_of)
                    self.assertGreater(up["effective_on"], as_of)

    def test_effective_on_separates_upcoming_limit_from_active(self) -> None:
        # Synthetic resolve check: reported_on <= as_of < effective_on must be upcoming, not active
        rows = [
            {
                "limit_id": "ad-limit_1",
                "scope_id": "scope_1",
                "ad_id": "ad_1",
                "max_spend_usd": 0.0,
                "remaining_capacity": 0,
                "effective_on": "2026-10-06",
                "reported_on": "2026-10-06",
                "reason": "Current cap is zero.",
            },
            {
                "limit_id": "ad-limit_2",
                "scope_id": "scope_1",
                "ad_id": "ad_1",
                "max_spend_usd": 125.0,
                "remaining_capacity": None,
                "effective_on": "2026-10-11",
                "reported_on": "2026-10-07",
                "reason": "Next release effective Oct 11.",
            },
            {
                "limit_id": "ad-limit_3",
                "scope_id": "scope_1",
                "ad_id": "ad_1",
                "max_spend_usd": 200.0,
                "remaining_capacity": None,
                "effective_on": "2026-10-08",
                "reported_on": "2026-10-12",
                "reason": "Future report after as_of.",
            },
        ]
        resolved = DatasetLoader._resolve_ad_limits(rows, as_of="2026-10-08")
        info = resolved[("scope_1", "ad_1")]
        self.assertEqual(info.active_limit["limit_id"], "ad-limit_1")
        self.assertEqual([u["limit_id"] for u in info.upcoming_limits], ["ad-limit_2"])

    def test_projected_reservation_net_value_formula(self) -> None:
        proj, nv = compute_projected_reservation_net_value(
            reservation_price_usd=135.0,
            historical_spend_usd=60.0,
            historical_outcomes=10,
            contribution_per_outcome_usd=9.20,
            incentive_cost_per_outcome_usd=0.55,
            floor_outcomes=True,
        )
        # 135 * 10 / 60 = 22.5 -> floor = 22; 22 * (9.20 - 0.55) - 135 = 190.30 - 135 = 55.30
        self.assertEqual(proj, 22)
        self.assertEqual(nv, 55.30)

    def test_test_feasibility_formula(self) -> None:
        res = compute_test_feasibility(
            arm_cost_usd=25.0,
            num_arms=2,
            one_time_fee_usd=10.0,
            available_for_test_usd=60.0,
            as_of="2026-06-05",
            decision_deadline="2026-06-15",
            delivery_days=3,
            reporting_window_days=7,
        )
        self.assertEqual(res["estimated_cost_usd"], 60.0)
        self.assertTrue(res["fits_budget"])
        self.assertEqual(res["expected_settle_date"], "2026-06-15")
        self.assertTrue(res["fits_deadline"])

    def test_discrete_bundle_enumeration_with_combined_guardrail(self) -> None:
        # Mimics a discrete multi-option bundle with combined 10% uninstall cap
        req = next(iter(self.sample_reqs.values()))
        bundle = self.loader.load_case(req)
        cands = compute_case_candidates(bundle)
        # Use two eligible scopes from bundle
        elig_scopes = [s["scope_id"] for s in bundle.scopes if s["eligible"] == 1]
        s1, s2 = elig_scopes[0], elig_scopes[1]
        opts = [
            DiscreteBookingOption(
                option_id="opt_A",
                legs=[DiscreteOptionLeg(s1, "ad_13", 60.0, 12, 3, 20)],  # 15% alone
                conflicts_with=["opt_bundle"],
            ),
            DiscreteBookingOption(
                option_id="opt_B",
                legs=[DiscreteOptionLeg(s2, "ad_12", 55.0, 8, 1, 20)],  # 5% alone
                conflicts_with=["opt_bundle"],
            ),
            DiscreteBookingOption(
                option_id="opt_bundle",
                legs=[
                    DiscreteOptionLeg(s1, "ad_13", 42.0, 10, 1, 12),
                    DiscreteOptionLeg(s2, "ad_12", 55.0, 7, 1, 18),
                ],  # combined 2/30 = 6.67% <= 10%, 17 outcomes
                conflicts_with=["opt_A", "opt_B"],
            ),
        ]
        # opt_A + opt_B = 4/40 = 10% (<= 10%), 20 outcomes, spend $115 -> beats bundle (17)!
        rules = ExtractedRules(discrete_options=opts, apply_secondary_limit_to_combined_rollout=True)
        res = allocate_budget(120.0, "max_confirmed_outcomes", cands, rules, "<=", 10.0)
        self.assertEqual(res.mode_used, "discrete_bundles")
        self.assertEqual(sum(a.allocation_usd for a in res.allocations), 115.0)
        self.assertEqual(res.unallocated_budget_usd, 5.0)

    def test_verifier_rejects_guardrail_cap_budget_and_cutoff_violations(self) -> None:
        req = self.sample_reqs["case_01"]
        # Bad plan: funds Boston video (fails 10% uninstall cap at 12%), wrong budget sum, future ref
        bad_row = {
            "case_id": "case_01",
            "allocations_json": json.dumps(
                [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 80}],
                separators=(",", ":"),
            ),
            "unallocated_budget_usd": "50",  # 80 + 50 != 180
            "decision_metrics_json": json.dumps(
                [
                    {
                        "ad_variant_id": "ad_12",
                        "scope": {"scope_id": "scope_29"},
                        "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                        "secondary": {
                            "name": "seven_day_uninstall_rate",
                            "value": 0.0,  # INVALID: pending must have value null!
                            "unit": "percent",
                            "status": "pending",
                            "operator": "<=",
                            "limit": 10.0,
                            "meets_limit": True,  # INVALID: pending must have meets_limit null!
                        },
                    }
                ],
                separators=(",", ":"),
            ),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps(
                [{"source_id": "secondary-report_05", "detail": "Future June 8 report"}],
                separators=(",", ":"),
            ),
            "rationale": "Bad test plan",
        }
        v = self.verifier.verify_row(req, bad_row)
        self.assertFalse(v.passed)
        joined = " | ".join(v.errors)
        self.assertIn("Budget reconciliation failed", joined)
        self.assertIn("Scope cap exceeded", joined)
        self.assertIn("violates secondary guardrail", joined)
        self.assertIn("Cutoff violation", joined)
        self.assertIn("status=pending", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
