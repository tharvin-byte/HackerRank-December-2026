# Token Usage and Cost Analysis

- **Generated (UTC):** 2026-12-13T06:47:17.530506+00:00
- **Requests in run:** 500
- **One-time media indexing calls included:** 35
- **Total model calls:** 318
- **Total input tokens:** 2,666,222 (of which cached input: 7,508)
- **Total output tokens:** 273,954
- **Total tokens:** 2,940,176
- **Average tokens per request:** 5,880.4
- **Estimated total cost (USD):** $0.7006
- **Estimated cost per request (USD):** $0.001401

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Cached Input | Output Tokens | Total Tokens | Est. Cost (USD) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| google-gemini | `gemini-3.5-flash-lite` | 309 | 2,645,598 | 7,508 | 258,093 | 2,903,691 | $0.5507 |
| google-gemini | `gemini-4-hydrogen` | 9 | 20,624 | 0 | 15,861 | 36,485 | $0.1499 |
| **TOTAL** | — | **318** | **2,666,222** | **7,508** | **273,954** | **2,940,176** | **$0.7006** |

## Per-Stage Breakdown

| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `active_vision` | 43 | 138,985 | 7,329 | 146,314 | $0.0252 |
| `media_index` | 9 | 20,624 | 15,861 | 36,485 | $0.1499 |
| `media_index_batch` | 26 | 113,407 | 37,133 | 150,540 | $0.0393 |
| `narrative_writer` | 16 | 120,248 | 11,776 | 132,024 | $0.0251 |
| `narrative_writer_batch` | 93 | 1,879,160 | 177,018 | 2,056,178 | $0.3871 |
| `rule_extraction` | 131 | 393,798 | 24,837 | 418,635 | $0.0740 |
