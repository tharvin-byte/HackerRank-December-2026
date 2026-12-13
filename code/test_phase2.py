"""Unit tests for Phase 2 LangGraph orchestration, rule extraction schema, and retry loop.

Uses a deterministic mock Gemini client so graph execution and verifier retry logic
can be tested cleanly offline with zero API calls.
"""

from __future__ import annotations

import json
import os
import unittest

from data_loader import DatasetLoader
from graph import build_campaign_graph
from llm_client import CallUsage
from narrative_writer import (
    ComparisonEntryModel,
    CreativeRecommendationModel,
    EvidenceRefModel,
    NarrativeOutputModel,
)
from rule_extractor import ExtractedRulesModel


DATASET_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset"
)


class MockGeminiClient:
    def __init__(self, inject_future_ref_on_first_attempt: bool = False) -> None:
        self.model = "mock-gemini"
        self.inject_future_ref = inject_future_ref_on_first_attempt
        self.narrative_calls = 0

    def generate_structured(
        self,
        *,
        stage: str,
        system_instruction: str,
        user_prompt: str,
        response_schema,
        media_paths=None,
        temperature: float = 0.0,
    ):
        usage = CallUsage(
            provider="mock",
            model=self.model,
            stage=stage,
            input_tokens=100,
            cached_input_tokens=0,
            output_tokens=50,
            total_tokens=150,
            estimated_cost_usd=0.0,
        )
        if stage == "rule_extraction":
            return ExtractedRulesModel(), usage
        if stage == "narrative_writer":
            self.narrative_calls += 1
            if self.inject_future_ref and self.narrative_calls == 1:
                # Deliberately cite future June 8 report (secondary-report_05) to test verifier retry loop!
                return (
                    NarrativeOutputModel(
                        creative_recommendations=[],
                        comparisons=[],
                        evidence_refs=[
                            EvidenceRefModel(source_id="secondary-report_05", detail="Future report trap")
                        ],
                        rationale="Draft with cutoff violation.",
                    ),
                    usage,
                )
            return (
                NarrativeOutputModel(
                    creative_recommendations=[
                        CreativeRecommendationModel(
                            ad_variant_id="ad_13",
                            element="video opening",
                            proposed_change="Open with the phone shot.",
                            reference="00:03–00:04",
                            source_id="video-segment_02",
                        )
                    ],
                    comparisons=[
                        ComparisonEntryModel(
                            status="proposed",
                            comparison_id=None,
                            arms=["current opening", "phone shot first"],
                            varied=["opening scene"],
                            held_fixed=["Seattle audience", "copy", "CTA"],
                            decision_rule="Switch if cost/order drops and uninstalls <= 10%.",
                        )
                    ],
                    evidence_refs=[
                        EvidenceRefModel(source_id="outcome-report_02", detail="Valid pre-cutoff report")
                    ],
                    rationale="Verified plan grounded in pre-cutoff evidence.",
                ),
                usage,
            )
        raise AssertionError(f"Unexpected stage: {stage}")


class TestPhase2LangGraph(unittest.TestCase):
    def test_graph_runs_end_to_end_and_retries_on_verifier_cutoff_error(self) -> None:
        loader = DatasetLoader(DATASET_DIR)
        req = next(
            r for r in loader.load_requests("sample_marketing_requests.csv") if r["case_id"] == "case_01"
        )
        mock_client = MockGeminiClient(inject_future_ref_on_first_attempt=True)
        app = build_campaign_graph(
            dataset_dir=DATASET_DIR,
            media_cache={"entries": {}},
            client=mock_client,
            max_retries=2,
        )
        state = app.invoke({"request": req, "trace_events": [], "token_usage": []})

        # First narrative attempt cited future report -> verifier rejected -> retried once -> passed!
        self.assertEqual(mock_client.narrative_calls, 2)
        self.assertTrue(state["verification"].passed)
        self.assertEqual(state["retry_count"], 1)

        # Python allocator still controlled allocations identically
        allocs = json.loads(state["output_row"]["allocations_json"])
        self.assertEqual(len(allocs), 2)
        self.assertEqual(state["output_row"]["unallocated_budget_usd"], "15")


if __name__ == "__main__":
    unittest.main(verbosity=2)
