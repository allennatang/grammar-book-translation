<<<<<<< HEAD
"""Precompute applicable ZhuangRules rules for XLR-MTOB training data."""
=======
"""Precompute applicable ZhuangRules rules for English translation inputs.

Example usage:

# FLORES 200
python src/mtob/generate_rule_caches.py \
  --dataset flores \
  --model Qwen/Qwen3.8-27B \
  --batch-size 4

# XLR-MTOB
python src/mtob/generate_rule_caches.py \
  --dataset mtob \
  --model Qwen/Qwen3.8-27B \
  --batch-size 4

# XLR-MTOB test set
python src/mtob/generate_rule_caches.py \
  --dataset mtob \
  --input-file data/splits/xlr_mtob/test_examples_ek_full.json \
  --output-dir data/rule_caches/xlr_mtob_test \
  --model Qwen/Qwen3.8-27B \
  --batch-size 4

Use batch-size 4 for 4 GPU, batch-size 2 for 2 GPU.

"""
>>>>>>> main

import sys

# Make the mtob package importable when this file is executed directly.
if __package__ in {None, ""}:
    package_dir = sys.path.pop(0)
    sys.path.insert(0, package_dir.rpartition("/")[0])

import argparse
import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm


def read_pairs(path: Path) -> list[dict]:
    pairs = []
    for index, item in enumerate(json.loads(path.read_text(encoding="utf-8"))):
<<<<<<< HEAD
        if not item.get("original") or not item.get("translation"):
            raise ValueError(f"No translation in {path} row {index}")
        pairs.append({
            "eng": item["original"],
            "kgv": item["translation"],
            "id": f"{path.stem}-{item.get('id', index)}",
        })
    return pairs


=======
        translation = item.get("ground_truth") or item.get("translation")
        if not item.get("original") or not translation:
            raise ValueError(f"No translation in {path} row {index}")
        pairs.append(
            {
                "eng": item["original"],
                "kgv": translation,
                "id": f"{path.stem}-{item.get('id', index)}",
            }
        )
    return pairs


def flores_pairs(dataset) -> list[dict]:
    return [
        {
            "eng": item["text"],
            "id": f"flores_plus-{split}-{item['id']}",
        }
        for split, rows in dataset.items()
        for item in rows
        if item["iso_639_3"] == "eng" and item["iso_15924"] == "Latn"
    ]


def read_flores_pairs() -> list[dict]:
    from datasets import load_dataset

    return flores_pairs(load_dataset("openlanguagedata/flores_plus", "eng_Latn"))


>>>>>>> main
def deduplicate_pairs(pairs):
    unique, seen = [], set()
    for pair in pairs:
        if pair["eng"] not in seen:
            unique.append(pair)
            seen.add(pair["eng"])
    return unique


def classify(sentences, rules, model, tokenizer, batch_size):
    from mtob.rule_selection import ask_llm_rule_applies

    applications = defaultdict(list)
    jobs = [(sentence, rule) for sentence in sentences for rule in rules]
    with tqdm(total=len(jobs), desc="Classifying rules", unit="pair") as progress:
        for start in range(0, len(jobs), batch_size):
<<<<<<< HEAD
            batch = jobs[start:start + batch_size]
=======
            batch = jobs[start : start + batch_size]
>>>>>>> main
            answers = ask_llm_rule_applies(
                [sentence for sentence, _ in batch],
                [rule for _, rule in batch],
                model_tokenizer=(model, tokenizer),
            )
            for (sentence, rule), applies in zip(batch, answers):
                if applies:
                    applications[sentence].append(rule["rule_id"])
            progress.update(len(batch))
    return applications


def format_cache(pairs, rules, applications):
    examples_by_rule = defaultdict(list)
    for pair in pairs:
        for rule_id in applications[pair["eng"]]:
<<<<<<< HEAD
            examples_by_rule[rule_id].append({
                **pair,
                "description": next(r["description"] for r in rules if r["rule_id"] == rule_id),
                "related_words": {},
            })
    return [{
        "description": rule["description"],
        "examples": examples_by_rule[rule["rule_id"]],
        "id": rule["rule_id"],
    } for rule in rules]
=======
            examples_by_rule[rule_id].append(
                {
                    **pair,
                    "description": next(
                        r["description"] for r in rules if r["rule_id"] == rule_id
                    ),
                    "related_words": {},
                }
            )
    return [
        {
            "description": rule["description"],
            "examples": examples_by_rule[rule["rule_id"]],
            "id": rule["rule_id"],
        }
        for rule in rules
    ]
>>>>>>> main


def chunks(items, size):
    for start in range(0, len(items), size):
<<<<<<< HEAD
        yield items[start:start + size]
=======
        yield items[start : start + size]
>>>>>>> main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--model-name", dest="model_name", required=True)
<<<<<<< HEAD
    parser.add_argument("--input-file", type=Path,
                        default=Path("data/splits/xlr_mtob/train_full_parallel.json"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("data/rule_caches/xlr_mtob"))
    parser.add_argument("--rules-path", type=Path, default="data/resources/zhuangrules/data/kalamang/code_rules_eng2kgv.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--debug", action="store_true",
                        help="Process only the first four training sentences")
=======
    parser.add_argument("--dataset", choices=("mtob", "flores"), required=True)
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--rules-path",
        type=Path,
        default="data/resources/zhuangrules/data/kalamang/code_rules_eng2kgv.json",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--debug", action="store_true", help="Process only the first four sentences"
    )
>>>>>>> main
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
<<<<<<< HEAD

    pairs = deduplicate_pairs(read_pairs(args.input_file))
=======
    if args.dataset == "flores" and args.input_file:
        parser.error("--input-file is only supported with --dataset mtob")

    if args.dataset == "mtob":
        input_file = args.input_file or Path(
            "data/splits/xlr_mtob/train_full_parallel.json"
        )
        pairs = deduplicate_pairs(read_pairs(input_file))
        args.output_dir = args.output_dir or (
            Path("data/rule_caches/xlr_mtob")
            if args.input_file is None
            else Path("data/rule_caches") / input_file.stem
        )
    else:
        pairs = read_flores_pairs()
        args.output_dir = args.output_dir or Path("data/rule_caches/flores_plus")
>>>>>>> main
    if args.debug:
        pairs = pairs[:4]
        args.output_dir /= "debug"
    rules = json.loads(args.rules_path.read_text(encoding="utf-8"))
    checkpoints = list(enumerate(chunks(pairs, 100), start=1))
    pending = [
        (index, checkpoint_pairs)
        for index, checkpoint_pairs in checkpoints
<<<<<<< HEAD
        if args.overwrite
        or not (args.output_dir / f"train_data_{index}.json").exists()
=======
        if args.overwrite or not (args.output_dir / f"chunk_{index}.json").exists()
>>>>>>> main
    ]
    if not pending:
        print("All rule-cache checkpoints already exist.")
        return

    from mtob.rule_selection import get_rule_classifier
<<<<<<< HEAD
=======

>>>>>>> main
    model, tokenizer = get_rule_classifier(args.model_name)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, checkpoint_pairs in pending:
<<<<<<< HEAD
        output = args.output_dir / f"train_data_{index}.json"
        sentences = list(dict.fromkeys(pair["eng"] for pair in checkpoint_pairs))
        applications = classify(
            sentences, rules, model, tokenizer, args.batch_size
        )
        output.write_text(json.dumps(
            format_cache(checkpoint_pairs, rules, applications),
            indent=2,
            ensure_ascii=False,
        ) + "\n", encoding="utf-8")
=======
        output = args.output_dir / f"chunk_{index}.json"
        sentences = list(dict.fromkeys(pair["eng"] for pair in checkpoint_pairs))
        applications = classify(sentences, rules, model, tokenizer, args.batch_size)
        output.write_text(
            json.dumps(
                format_cache(checkpoint_pairs, rules, applications),
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
>>>>>>> main
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
<<<<<<< HEAD


=======
>>>>>>> main
