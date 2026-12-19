#!/usr/bin/env python3
"""Normalize generated parallel data to JSON Lines for fine-tuning."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtob.finetuning.data import load_parallel_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path, help="JSON list or JSONL with source/target or MTOB fields")
    parser.add_argument("--direction", choices=("ek", "ke"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = load_parallel_file(args.input_file, args.direction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for source, target in pairs:
            output.write(json.dumps({"source": source, "target": target}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pairs)} pairs to {args.output}")


if __name__ == "__main__":
    main()
