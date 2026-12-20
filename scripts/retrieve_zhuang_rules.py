"""
Retrieve applicable ZhuangRules rules for Zhuang - Chinese parallel data translation.

python scripts/retrieve_zhuang_rules.py --direction zh2za --batch-size 4
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_examples(path: Path) -> list[dict]:
    """Flatten zhuangrules_v0's rule -> examples structure."""
    rows = []
    for rule in json.loads(path.read_text(encoding="utf-8")):
        for index, example in enumerate(rule["examples"]):
            rows.append({
                "za": example["za"],
                "zh": example["zh"],
                "related_words": example.get("related_words", {}),
                "type": example.get("type"),
                "id": example.get(
                    "test_instance_id", f"{rule['rule_id']}-example-{index}"
                ),
            })
    return rows


def classify(sentences, rules, model, tokenizer, batch_size, direction):
    from mtob.rule_selection import ask_llm_rule_applies

    source_language, target_language = (
        ("Zhuang", "Chinese") if direction == "za2zh" else ("Chinese", "Zhuang")
    )
    jobs = [(sentence, rule) for sentence in sentences for rule in rules]
    applications = defaultdict(list)
    with tqdm(total=len(jobs), desc="Classifying rules", unit="pair") as progress:
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            answers = ask_llm_rule_applies(
                [sentence for sentence, _ in batch],
                [rule for _, rule in batch],
                model_tokenizer=(model, tokenizer),
                language_name="Zhuang",
                source_language=source_language,
                target_language=target_language,
            )
            for (sentence, rule), applies in zip(batch, answers):
                if applies:
                    applications[sentence].append(rule["rule_id"])
            progress.update(len(batch))
    return applications


def format_cache(examples, rules, applications, source_key):
    by_rule = defaultdict(list)
    for example in examples:
        for rule_id in applications[example[source_key]]:
            by_rule[rule_id].append(example)
    return [
        {
            "id": rule["rule_id"],
            "description": rule["description"],
            "examples": by_rule[rule["rule_id"]],
        }
        for rule in rules
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=("za2zh", "zh2za"), default="za2zh")
    parser.add_argument("--model", "--model-name", dest="model_name", default="Qwen/Qwen3.8-27B")
    parser.add_argument(
        "--examples-path",
        type=Path,
        default=ROOT / "data/resources/zhuangrules/data/zhuangrules_v0.json",
    )
    parser.add_argument("--rules-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.chunk_size < 1:
        parser.error("--batch-size and --chunk-size must be at least 1")

    args.rules_path = args.rules_path or (
        ROOT / "data/resources/zhuangrules/data/code_grammars"
        / f"code_grammars_{args.direction}.json"
    )
    args.output_dir = args.output_dir or (
        ROOT / "data/rule_caches/zhuangrules" / args.direction
    )
    rules = json.loads(args.rules_path.read_text(encoding="utf-8"))
    examples = load_examples(args.examples_path)
    source_key = "za" if args.direction == "za2zh" else "zh"
    chunks = [
        examples[start:start + args.chunk_size]
        for start in range(0, len(examples), args.chunk_size)
    ]
    checkpoints = [args.output_dir / f"chunk_{i}.json" for i in range(1, len(chunks) + 1)]
    pending = [
        (index, chunk)
        for index, chunk in enumerate(chunks, start=1)
        if args.overwrite or not checkpoints[index - 1].exists()
    ]
    if pending:
        from mtob.rule_selection import get_rule_classifier

        model, tokenizer = get_rule_classifier(args.model_name)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for index, chunk in pending:
            sentences = list(dict.fromkeys(example[source_key] for example in chunk))
            applications = classify(
                sentences, rules, model, tokenizer, args.batch_size, args.direction
            )
            output = checkpoints[index - 1]
            output.write_text(
                json.dumps(
                    format_cache(chunk, rules, applications, source_key),
                    indent=2,
                    ensure_ascii=False,
                ) + "\n",
                encoding="utf-8",
            )
            print(f"Saved {output}")
    else:
        print("All rule-cache checkpoints already exist.")

    merged = {}
    for checkpoint in checkpoints:
        for entry in json.loads(checkpoint.read_text(encoding="utf-8")):
            merged.setdefault(entry["id"], {
                "id": entry["id"],
                "description": entry["description"],
                "examples": [],
            })["examples"].extend(entry["examples"])
    output = args.output_dir / "all.json"
    output.write_text(
        json.dumps(list(merged.values()), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
