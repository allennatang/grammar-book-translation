#!/usr/bin/env python3
"""Compute corpus chrF++ for Zhuang translation results.

python scripts/evaluate_zhuang_chrf.py \
  --input-file results/zhuang_cv/za2zh/all_translations.json
"""

import argparse
import json
from pathlib import Path


def load_translations(path: Path) -> tuple[list[str], list[str]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input must be a non-empty JSON list")
    if not all(
        isinstance(row, dict) and row.get("translation") and row.get("ground_truth")
        for row in rows
    ):
        raise ValueError("Every row must contain translation and ground_truth")
    return (
        [row["translation"] for row in rows],
        [row["ground_truth"] for row in rows],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, required=True)
    args = parser.parse_args()

    predictions, references = load_translations(args.input_file)

    from sacrebleu.metrics import CHRF

    result = CHRF(word_order=2).corpus_score(predictions, [references])
    print(f"Examples: {len(predictions)}")
    print(f"chrF++: {result.score:.2f}")


if __name__ == "__main__":
    main()
