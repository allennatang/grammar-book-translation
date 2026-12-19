# Fine-tuned adapter evaluation

Test set: `data/splits/test_examples_ek.json` (English → Kalamang).
Scores are chrF++ (chrF with word order 2).

| Adapter | Model | Status | Examples | chrF++ |
|---|---|---:|---:|---:|
| `nllb200-1.3b-ek-mtob-flores` | `facebook/nllb-200-distilled-1.3B` | completed | 50 | 31.73 |
| `nllb200-1.3b-ek-mtob-flores-cfg` | `facebook/nllb-200-distilled-1.3B` | completed | 50 | 31.90 |
| `nllb200-1.3b-ek-mtob-only` | `facebook/nllb-200-distilled-1.3B` | completed | 50 | 29.63 |
| `qwen38-27b-ek-flores-dev-a100` | `Qwen/Qwen3.8-27B` | completed | 50 | 39.48 |
| `qwen38-27b-ek-mtob-only-a100` | `Qwen/Qwen3.8-27B` | completed | 50 | 36.31 |

Predictions and per-adapter metrics are stored in each adapter directory as `predictions.json` and `chrfpp_metrics.json`.
Evaluation logs and statuses are stored there as `evaluation.log` and `evaluation_status.txt`.
