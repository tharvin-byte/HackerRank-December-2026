# Token Usage and Cost Analysis

- **Generated (UTC):** 2026-12-13T04:26:51.760600+00:00
- **Requests in run:** 500
- **One-time media indexing calls included:** 35
- **Total model calls:** 233
- **Total input tokens:** 1,361,270 (of which cached input: 0)
- **Total output tokens:** 149,749
- **Total tokens:** 1,511,019
- **Average tokens per request:** 3,022.0
- **Estimated total cost (USD):** $0.4313
- **Estimated cost per request (USD):** $0.000863

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Cached Input | Output Tokens | Total Tokens | Est. Cost (USD) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| google-gemini | `gemini-3.5-flash-lite` | 224 | 1,340,646 | 0 | 133,888 | 1,474,534 | $0.2814 |
| google-gemini | `gemini-4-hydrogen` | 9 | 20,624 | 0 | 15,861 | 36,485 | $0.1499 |
| **TOTAL** | — | **233** | **1,361,270** | **0** | **149,749** | **1,511,019** | **$0.4313** |

## Per-Stage Breakdown

| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `active_vision` | 37 | 124,674 | 6,668 | 131,342 | $0.0227 |
| `media_index` | 9 | 20,624 | 15,861 | 36,485 | $0.1499 |
| `media_index_batch` | 26 | 113,407 | 37,133 | 150,540 | $0.0393 |
| `narrative_writer` | 9 | 68,091 | 5,336 | 73,427 | $0.0134 |
| `narrative_writer_batch` | 35 | 676,801 | 62,099 | 738,900 | $0.1388 |
| `rule_extraction` | 117 | 357,673 | 22,652 | 380,325 | $0.0672 |
