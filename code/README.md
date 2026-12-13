# Campaign Decision Agent — Solution README

## Overview

This solution implements a **deterministic-first LangGraph campaign decision agent** and an **independent SQLite-backed evaluator** for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*).

### Architecture & Responsibility Split

- **Deterministic Python owns all financial, temporal, and verification logic:**
  - `data_loader.py` enforces `reported_on <= as_of` across every SQLite table, resolves active `ad_limits` using **both** `reported_on <= as_of` and `effective_on <= as_of` (keeping future-effective releases in `upcoming_limits`), deduplicates multi-snapshot reports, and harvests explicit peer delivery IDs named in `question`.
  - `metrics.py` implements fixed, unit-tested math functions (no general code sandbox): raw-count pooling across deliveries/arms, `cost_per_outcome`, `net_value`, `max_confirmed_outcomes`, floor-rounded reservation projections, `extract_and_compute_test_feasibility()` (both arms + fees + pacing + calendar settlement deadline), capacity-to-spend limits, and unhandled-math flagging.
  - `allocator.py` decides **all** dollar allocations in Python: filters out disqualified ads (ineligible scope, failed/pending secondary guardrail, zero caps/capacity, qualitative disqualifications), supports divisible objective ranking, mutually exclusive full-budget reservation enumeration, and discrete non-proratable bundle enumeration with combined rollout guardrails, leaving unsupported dollars in `unallocated_budget_usd`.
  - `verifier.py` independently queries SQLite to verify the secondary guardrail (including exact non-conflicting discrete bundle subset combined-rollout checks), scope eligibility, scope/ad/capacity caps, budget reconciliation, cutoff compliance on all cited IDs, `pending <-> null` invariants, and compact single-line JSON.
- **Gemini Multimodal AI (`gemini-3.5-flash-lite`) inside ONE unified LangGraph `StateGraph` (`graph.py`) handles multimodal and language tasks:**
  - `build_media_cache.py` performs one-time per-campaign side-by-side indexing of the 77 creative `.jpg`/`.mp4` assets aligned to exact `video_segment_metrics.sqlite` millisecond windows.
  - `rule_extractor.py` parses unambiguous finance clauses and exact full-sentence pure-cap boilerplate deterministically (never substring-skipping rows that append extra caveats or test-slot quotes) and calls Gemini (plus targeted raw-media Active Vision when visual handoff specs exist) to extract qualitative rules into `ExtractedRules`.
  - `graph.py` compiles a single canonical `build_campaign_batch_graph(...)` LangGraph `StateGraph` used for **both** single-case (`--batch-size 1`) and campaign-batched (`--batch-size 6`) execution (`harvest_evidence -> route_cases -> extract_rules_and_vision -> compute_and_allocate -> write_narratives -> verify_plans -> conditional retry_failed_cases -> verify_plans`), eliminating dual code paths.
  - `narrative_writer.py` takes Python's fixed allocations, metrics, and `python_test_feasibility` math as truth, writes `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, and `rationale`, and deterministically enforces Python's computed test feasibility numbers on proposed comparisons.
  - `main.py --fresh` clears stale `traces/*.json` before executing so `output.csv`, `traces/`, `evaluation.md`, and `usage_report.md` belong to one consistent `run_id`.

---

## Setup Instructions

Requires **Python 3.10+** and a Google Gemini API key (`GEMINI_API_KEY`).

```bash
# 1. From the repository root, create a virtual environment and install dependencies
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r code/requirements.txt

# 2. Configure your local .env (copy from code/.env.example — never commit .env)
#    GEMINI_API_KEY=<your_key>
#    GEMINI_MODEL=gemini-3.5-flash-lite
#    GEMINI_RPM=12   # optional rate-limit pacing for Free Tier (set 0 or omit on Paid Tier)
```

---

## Reproduction Commands

Run from the repository root (with `dataset/` intact):

```bash
# Reproduce output.csv for all 500 scored requests (auto-builds media_cache.json if missing)
python code/main.py --fresh

# Run the independent evaluator to regenerate evaluation/evaluation.md and evaluation/usage_report.md
python code/evaluation/main.py
```

Additional commands for testing and benchmarking:

```bash
# Run deterministic Phase 1 and LangGraph Phase 2 unit tests (no API key needed)
python code/test_phase1.py
python code/test_phase2.py
python code/benchmark_samples.py

# Run on the 37 worked samples and evaluate against dataset/sample_output.csv
python code/main.py --samples --fresh
python code/evaluation/main.py --samples --eval-md code/evaluation/sample_evaluation.md --usage-md code/evaluation/sample_usage_report.md
```

---

## How the Solution Uses A/B Comparisons

1. **Completed comparisons (`ab_tests.sqlite`, `reported_on <= as_of`):** `metrics.py` deterministically pools spend, qualifying outcomes, and secondary numerators/denominators across all deliveries assigned to each arm, computing arm-level cost per outcome, secondary rates, and guardrail pass/fail. `narrative_writer.py` emits `status: "analyzed"` entries citing exact `comparison_id` and `arm_id` values and explaining what changed vs. what was held fixed.
2. **Proposed comparisons:** When the request asks for a follow-up test or recommends a creative edit to test, the agent emits `status: "proposed"` (`comparison_id: null`), isolates a single variable in `varied`, lists constants in `held_fixed`, and states both primary and secondary pass criteria in `decision_rule`. When test prices or deadlines are specified, it includes `estimated_cost_usd` (sum of both arms plus fees), `available_for_test_usd` (equal to `unallocated_budget_usd`), `fits_budget`, and (when a test deadline is given) `fits_deadline`. Proposed test costs are never deducted from `unallocated_budget_usd`.

---

## How the Independent Evaluator Reviews Decisions

`code/evaluation/main.py` is a **100% standalone SQLite auditor** with **zero imports from any agent module** (no shared `DatasetLoader`, `metrics.py`, `allocator.py`, or `verifier.py`, eliminating shared-bug bias). It re-queries all 8 SQLite databases independently for every `case_id` and grades three pillars:

- **Evidence:** Checks saved agent trace presence, exact `output.csv` ↔ `traces/case_*.json` synchronization across all 8 columns, single-`run_id` consistency reporting, non-empty `evidence_refs_json`, and zero citations with `reported_on > as_of`.
- **Reasoning:** Independently recomputes secondary rates and `meets_limit` flags against SQLite, verifies `pending <-> null` invariants, checks `comparisons_json` schema completeness, and checks non-empty `rationale`.
- **Decision:** Independently verifies scope eligibility (`eligible == 1`), secondary metric guardrail compliance (including exact non-conflicting discrete-bundle subset combined-rollout checks from saved trace rules), qualitative/visual disqualification adherence from saved traces, scope `max_spend_usd`, active `ad_limits` (using both `reported_on <= as_of` and `effective_on <= as_of`), `remaining_capacity`, and exact budget reconciliation (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`).

**Important Distinction:** Ground-truth accuracy on the **37 labelled worked samples** (`dataset/sample_output.csv`) is reported separately from the **500 scored requests**, which do not have published ground-truth labels and are therefore audited for **evidence, mathematical, and constraint consistency** rather than proven correct against hidden labels.

---

## Model Costs & Nondeterminism Notes

- **Token & cost reporting:** Exact model call counts, input/cached/output token totals, per-request averages, and estimated USD costs for the final 500-case run are recorded in `evaluation/usage_report.md` (318 total calls, \$0.7006 total estimated cost: all 500 scored requests plus 68 batched media files on `gemini-3.5-flash-lite` at \$0.5507, and the initial 9 one-time media index entries on `gemini-4-hydrogen` at \$0.1499).
- **Determinism & variance:** All SQL filtering, metric calculations, budget allocations, and verification checks are deterministic Python (`allocator.py`, `metrics.py`, `verifier.py`). All Gemini calls use `temperature=0.0` with Pydantic structured JSON schemas, though minor wording variance in `rationale`, creative phrasing, or qualitative rule extraction can still occur across runs due to LLM inference nondeterminism.
