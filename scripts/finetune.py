#!/usr/bin/env python3
"""Fine-tune a causal language model using a YAML experiment config."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mtob.finetuning.trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to an experiment YAML file")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
