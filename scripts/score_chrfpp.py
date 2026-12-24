#!/usr/bin/env python3
"""Score evaluator-compatible predictions with chrF++."""

import argparse
import json
from uuid import uuid4
from pathlib import Path

import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = json.loads(args.predictions.read_text(encoding="utf-8"))
    if not rows or not all("translation" in row and "ground_truth" in row for row in rows):
        raise ValueError("Prediction file must contain translation and ground_truth for every row")
    metric = evaluate.load("chrf", experiment_id=uuid4().hex)
    score = metric.compute(
        predictions=[row["translation"] for row in rows],
        references=[[row["ground_truth"]] for row in rows],
        word_order=2,
    )
    result = {"metric": "chrF++", "test_examples": len(rows), **score}
    output = args.output or args.predictions.with_name("chrfpp_metrics.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
