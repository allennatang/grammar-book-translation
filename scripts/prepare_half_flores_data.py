#!/usr/bin/env python3
"""Create a fixed MTOB validation split and deterministic half-size train files."""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mtob.finetuning.data import load_parallel_file


def write_pairs(path: Path, pairs: list[tuple[str, str]]) -> None:
    records = [{"original": source, "translation": target} for source, target in pairs]
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=65)
    parser.add_argument(
        "--flores-file",
        type=Path,
        default=ROOT / "results/Qwen_Qwen3.8-27B/flores_plus/dev/ek_rules_cached_n_words=2_n_sentences=2_max=128.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/finetune")
    args = parser.parse_args()

    mtob_pairs = load_parallel_file(ROOT / "/home/mila/t/tanga/CODE/grammar-book-translation/results/Qwen_Qwen3.8-27B/xlr_mtob/train/ek_rules_cached_n_words=2_n_sentences=2_max=128.json", "ek")
    indices = list(range(len(mtob_pairs)))
    random.Random(args.seed).shuffle(indices)
    validation_count = max(1, round(len(indices) * 0.1))
    validation_indices = set(indices[:validation_count])
    validation_pairs = [pair for i, pair in enumerate(mtob_pairs) if i in validation_indices]
    mtob_train_pairs = [pair for i, pair in enumerate(mtob_pairs) if i not in validation_indices]

    flores_pairs = load_parallel_file(args.flores_file, "ek")
    half_mtob_count = (len(mtob_train_pairs) + 1) // 2
    half_flores_count = len(flores_pairs) // 2
    half_mtob_pairs = random.Random(args.seed).sample(mtob_train_pairs, half_mtob_count)
    half_flores_pairs = random.Random(args.seed + 1).sample(flores_pairs, half_flores_count)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "mtob_train": (mtob_train_pairs, f"mtob_train_seed{args.seed}.json"),
        "validation": (validation_pairs, f"mtob_validation_seed{args.seed}.json"),
        "mtob_half": (half_mtob_pairs, f"mtob_train_half_seed{args.seed}.json"),
        "flores_half": (half_flores_pairs, f"flores_dev_half_seed{args.seed}.json"),
    }
    for pairs, filename in outputs.values():
        write_pairs(args.output_dir / filename, pairs)

    manifest = {
        "direction": "ek",
        "seed": args.seed,
        "mtob_train_source": "data/splits/train_examples.json",
        "flores_source": str(args.flores_file),
        "mtob_original_count": len(mtob_pairs),
        "validation_count": len(validation_pairs),
        "mtob_train_count": len(mtob_train_pairs),
        "mtob_half_count": len(half_mtob_pairs),
        "flores_count": len(flores_pairs),
        "flores_half_count": len(half_flores_pairs),
        "half_mixed_train_count": len(half_mtob_pairs) + len(half_flores_pairs),
        "sampling_seeds": {"mtob_half": args.seed, "flores_half": args.seed + 1},
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
