"""Precompute ZhuangRules rule caches for Chinese FLORES+ inputs.

# Flores-200
python src/mtob/generate_rule_caches_zhuang.py \
  --dataset flores \
  --model Qwen/Qwen3.8-27B \
  --config cmn_Hans \
  --batch-size 2

# ZhuangRules Zhuang--Chinese parallel sentences
python src/mtob/generate_rule_caches_zhuang.py \
  --dataset zhuangrules \
  --direction zh2za \
  --model Qwen/Qwen3.8-27B \
  --batch-size 2
"""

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


def read_flores_pairs(config: str, split: str | None = None) -> list[dict]:
    from datasets import load_dataset

    dataset = load_dataset("openlanguagedata/flores_plus", config)
    return [
        {
            "zh": row["text"],
            "id": f"flores_plus-{split_name}-{row['id']}",
        }
        for split_name, rows in dataset.items()
        if split is None or split_name == split
        for row in rows
        if row["iso_639_3"] == "cmn" and row["iso_15924"] == "Hans"
    ]


def read_zhuangrules_pairs(path: Path) -> list[dict]:
    pairs = []
    for rule in json.loads(path.read_text(encoding="utf-8")):
        for index, example in enumerate(rule["examples"]):
            if example.get("type") != "sentence":
                continue
            pairs.append(
                {
                    "za": example["za"],
                    "zh": example["zh"],
                    "id": example.get(
                        "test_instance_id", f"{rule['rule_id']}-example-{index}"
                    ),
                }
            )
    return pairs


def classify(sentences, rules, model, tokenizer, batch_size, direction):
    from mtob.rule_selection import ask_llm_rule_applies

    applications = defaultdict(list)
    jobs = [(sentence, rule) for sentence in sentences for rule in rules]
    with tqdm(total=len(jobs), desc="Classifying Zhuang rules", unit="pair") as progress:
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start : start + batch_size]
            answers = ask_llm_rule_applies(
                [sentence for sentence, _ in batch],
                [rule for _, rule in batch],
                model_tokenizer=(model, tokenizer),
                language_name="Zhuang",
                source_language="Chinese" if direction == "zh2za" else "Zhuang",
                target_language="Zhuang" if direction == "zh2za" else "Chinese",
            )
            for (sentence, rule), applies in zip(batch, answers):
                if applies:
                    applications[sentence].append(rule["rule_id"])
            progress.update(len(batch))
    return applications


def format_cache(pairs, rules, applications, direction):
    examples_by_rule = defaultdict(list)
    source_key = "zh" if direction == "zh2za" else "za"
    for pair in pairs:
        for rule_id in applications[pair[source_key]]:
            example = {"zh": pair["zh"], "id": pair["id"]}
            if "za" in pair:
                example["za"] = pair["za"]
            examples_by_rule[rule_id].append(example)
    return [
        {
            "id": rule["rule_id"],
            "description": rule["description"],
            "examples": examples_by_rule[rule["rule_id"]],
        }
        for rule in rules
    ]


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def merge_checkpoints(output_dir: Path, checkpoints) -> None:
    merged = {}
    for index, _ in checkpoints:
        checkpoint = output_dir / f"chunk_{index}.json"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing rule-cache checkpoint: {checkpoint}")
        for entry in json.loads(checkpoint.read_text(encoding="utf-8")):
            merged.setdefault(
                entry["id"],
                {"id": entry["id"], "description": entry["description"], "examples": []},
            )["examples"].extend(entry["examples"])
    merged_path = output_dir / "all.json"
    merged_path.write_text(
        json.dumps(list(merged.values()), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {merged_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--model-name", dest="model_name", required=True)
    parser.add_argument("--dataset", choices=("flores", "zhuangrules"), required=True)
    parser.add_argument("--config", default="cmn_Hans")
    parser.add_argument("--split", choices=("dev", "devtest"))
    parser.add_argument("--direction", choices=("zh2za", "za2zh"), default="zh2za")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--rules-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.rules_path is None:
        args.rules_path = Path(
            "data/resources/zhuangrules/data/code_grammars"
            f"/code_grammars_{args.direction}.json"
        )
    if args.dataset == "flores" and args.direction != "zh2za":
        parser.error("FLORES Chinese inputs require --direction zh2za")
    if args.output_dir is None:
        flores_cache_name = args.config if args.split is None else f"{args.config}_{args.split}"
        args.output_dir = (
            Path("data/rule_caches/flores_zhuang") / flores_cache_name
            if args.dataset == "flores"
            else Path("data/rule_caches/zhuangrules") / args.direction
        )
    if args.dataset == "flores":
        pairs = read_flores_pairs(args.config, args.split)
    else:
        pairs = read_zhuangrules_pairs(
            Path("data/resources/zhuangrules/data/zhuangrules_v0.json")
        )
    if not pairs:
        parser.error(
            f"No input pairs found for dataset={args.dataset!r}, config={args.config!r}. "
            "Check the FLORES language-code filter and dataset configuration."
        )
    if args.debug:
        pairs = pairs[:4]
        args.output_dir /= "debug"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rules = json.loads(args.rules_path.read_text(encoding="utf-8"))
    checkpoints = list(enumerate(chunks(pairs, 100), start=1))
    pending = [
        (index, checkpoint_pairs)
        for index, checkpoint_pairs in checkpoints
        if args.overwrite or not (args.output_dir / f"chunk_{index}.json").exists()
    ]
    if not pending:
        print("All rule-cache checkpoints already exist.")
        merge_checkpoints(args.output_dir, checkpoints)
        return

    from mtob.rule_selection import get_rule_classifier

    model, tokenizer = get_rule_classifier(args.model_name)
    for index, checkpoint_pairs in pending:
        output = args.output_dir / f"chunk_{index}.json"
        source_key = "zh" if args.direction == "zh2za" else "za"
        sentences = list(dict.fromkeys(pair[source_key] for pair in checkpoint_pairs))
        applications = classify(
            sentences, rules, model, tokenizer, args.batch_size, args.direction
        )
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                format_cache(checkpoint_pairs, rules, applications, args.direction),
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
        print(f"Saved {output}")

    merge_checkpoints(args.output_dir, checkpoints)


if __name__ == "__main__":
    main()
