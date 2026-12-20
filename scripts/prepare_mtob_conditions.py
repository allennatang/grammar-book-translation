#!/usr/bin/env python3
"""Prepare seeded human-MTOB and Qwen-translated-MTOB fine-tuning datasets, as well as 50/50 combinations."""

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
        "--translated-mtob-file",
        "--mtob-file",
        dest="translated_mtob_file",
        type=Path,
        default=ROOT / "results/Qwen_Qwen3.8-27B/xlr_mtob/train/ek_rules_cached_n_words=2_n_sentences=2_max=128.json",
        help="Qwen-generated translations of XLR-MTOB training sources",
    )
    parser.add_argument(
        "--human-mtob-file",
        "--full-mtob-file",
        dest="human_mtob_file",
        type=Path,
        default=ROOT / "data/splits/xlr_mtob/train_full_parallel.json",
        help="Human-translated full parallel XLR-MTOB training data",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/finetune")
    args = parser.parse_args()

    human_pairs = load_parallel_file(args.human_mtob_file, "ek")
    indices = list(range(len(human_pairs)))
    random.Random(args.seed).shuffle(indices)

    # Validation set for human MTOB
    validation_count = max(1, round(len(indices) * 0.1))
    validation_indices = set(indices[:validation_count])
    validation_pairs = [pair for i, pair in enumerate(human_pairs) if i in validation_indices]

    # Train set for human MTOB
    human_train_pairs = [pair for i, pair in enumerate(human_pairs) if i not in validation_indices]

    # Half of train set for human MTOB
    human_half_count = (len(human_train_pairs) + 1) // 2
    human_half_pairs = random.Random(args.seed).sample(human_train_pairs, human_half_count)

    # Translated MTOB - use the same validation set
    translated_pairs = load_parallel_file(args.translated_mtob_file, "ek")
    validation_sources = {source for source, _ in validation_pairs}

    # Train set for translated MTOB
    translated_train_pairs = [
        pair for pair in translated_pairs if pair[0] not in validation_sources
    ]

    # Half of train set for translated MTOB
    translated_half_count = (len(translated_train_pairs) + 1) // 2
    translated_half_pairs = random.Random(args.seed + 1).sample(
        translated_train_pairs, translated_half_count
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "human_train": (human_train_pairs, f"human_mtob_train_seed{args.seed}.json"),
        "validation": (validation_pairs, f"human_mtob_validation_seed{args.seed}.json"),
        "human_half": (human_half_pairs, f"human_mtob_half_seed{args.seed}.json"),
        "translated_train": (translated_train_pairs, f"translated_mtob_train_seed{args.seed}.json"),
        "translated_half": (
            translated_half_pairs,
            f"translated_mtob_half_seed{args.seed}.json",
        ),
        "human_and_translated_half": (
            human_half_pairs + translated_half_pairs,
            f"human_mtob_half_translated_mtob_half_seed{args.seed}.json",
        ),
    }
    for pairs, filename in outputs.values():
        write_pairs(args.output_dir / filename, pairs)

    manifest = {
        "_comment": "Metadata describing the prepared fine-tuning datasets: source files, split counts, and sampling seeds. This is not training data.",
        "direction": "ek",
        "seed": args.seed,
        "human_mtob_source": str(args.human_mtob_file.resolve()),
        "translated_mtob_source": str(args.translated_mtob_file.resolve()),
        "human_mtob_original_count": len(human_pairs),
        "validation_count": len(validation_pairs),
        "human_mtob_train_count": len(human_train_pairs),
        "human_mtob_half_count": len(human_half_pairs),
        "translated_mtob_original_count": len(translated_pairs),
        "translated_mtob_excluded_validation_sources": len(translated_pairs) - len(translated_train_pairs),
        "translated_mtob_available_count": len(translated_train_pairs),
        "translated_mtob_half_count": len(translated_half_pairs),
        "combined_half_train_count": len(human_half_pairs) + len(translated_half_pairs),
        "sampling_seeds": {
            "validation": args.seed,
            "human_mtob_half": args.seed,
            "translated_mtob_half": args.seed + 1,
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
