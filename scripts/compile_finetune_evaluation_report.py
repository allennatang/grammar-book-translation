#!/usr/bin/env python3
"""Compile adapter chrF++ scores and evaluation status into one Markdown report."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/finetune"
REPORT = RESULTS / "all_adapters_evaluation.md"


def main() -> None:
    lines = [
        "# Fine-tuned adapter evaluation",
        "",
        "Test set: `data/splits/test_examples_ek.json` (English → Kalamang).",
        "Scores are chrF++ (chrF with word order 2).",
        "",
        "| Adapter | Model | Status | Examples | chrF++ |",
        "|---|---|---:|---:|---:|",
    ]
    adapters = sorted(
        path.parent
        for path in RESULTS.glob("*/adapter_model.safetensors")
    )
    for adapter_dir in adapters:
        config_path = adapter_dir / "run_config.json"
        status_path = adapter_dir / "evaluation_status.txt"
        metrics_path = adapter_dir / "chrfpp_metrics.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        status = status_path.read_text(encoding="utf-8").strip() if status_path.exists() else "not run"
        model = config.get("model_name", "unknown")
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            status = "completed"
            examples = str(metrics.get("test_examples", "—"))
            chrfpp = f"{metrics.get('score', float('nan')):.2f}"
        else:
            examples = chrfpp = "—"
        lines.append(
            f"| `{adapter_dir.name}` | `{model}` | {status} | {examples} | {chrfpp} |"
        )
    lines.extend([
        "",
        "Predictions and per-adapter metrics are stored in each adapter directory as `predictions.json` and `chrfpp_metrics.json`.",
        "Evaluation logs and statuses are stored there as `evaluation.log` and `evaluation_status.txt`.",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
