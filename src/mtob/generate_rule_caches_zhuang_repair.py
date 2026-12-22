"""Repair a Zhuang FLORES rule cache by classifying only missing sentences.

Example:

    python src/mtob/generate_rule_caches_zhuang_repair.py \
      --dataset flores --config cmn_Hans --split dev \
      --model Qwen/Qwen3.8-27B --batch-size 2 \
      --output-dir data/rule_caches/flores_zhuang/cmn_Hans
"""

import sys

if __package__ in {None, ""}:
    package_dir = sys.path.pop(0)
    sys.path.insert(0, package_dir.rpartition("/")[0])

import argparse
import json
from pathlib import Path

from mtob.generate_rule_caches_zhuang import (
    classify,
    format_cache,
    read_flores_pairs,
    read_zhuangrules_pairs,
)


def load_chunks(output_dir: Path) -> list[dict]:
    merged = output_dir / "all.json"
    if merged.exists():
        return json.loads(merged.read_text(encoding="utf-8"))
    entries = []
    for path in sorted(output_dir.glob("chunk_*.json")):
        entries.extend(json.loads(path.read_text(encoding="utf-8")))
    if not entries:
        raise FileNotFoundError(f"No existing rule-cache chunks found at {output_dir}")
    return entries


def merge_entries(entries: list[dict]) -> list[dict]:
    merged = {}
    for entry in entries:
        target = merged.setdefault(
            entry["id"],
            {"id": entry["id"], "description": entry["description"], "examples": []},
        )
        target["examples"].extend(entry["examples"])
    return list(merged.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--model-name", dest="model_name", required=True)
    parser.add_argument("--dataset", choices=("flores", "zhuangrules"), default="flores")
    parser.add_argument("--config", default="cmn_Hans")
    parser.add_argument("--split", choices=("dev", "devtest"), default="dev")
    parser.add_argument("--direction", choices=("zh2za", "za2zh"), default="zh2za")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rules-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.dataset == "flores" and args.direction != "zh2za":
        parser.error("FLORES Chinese inputs require --direction zh2za")

    rules_path = args.rules_path or Path(
        "data/resources/zhuangrules/data/code_grammars"
        f"/code_grammars_{args.direction}.json"
    )
    pairs = (
        read_flores_pairs(args.config, args.split)
        if args.dataset == "flores"
        else read_zhuangrules_pairs(
            Path("data/resources/zhuangrules/data/zhuangrules_v0.json")
        )
    )
    if not pairs:
        parser.error("No input pairs found")

    existing = load_chunks(args.output_dir)
    source_key = "zh" if args.direction == "zh2za" else "za"
    cached_sources = {
        example[source_key]
        for entry in existing
        for example in entry["examples"]
        if source_key in example
    }
    missing = [pair for pair in pairs if pair[source_key] not in cached_sources]
    print(f"Existing cached sentences: {len(cached_sources)}")
    print(f"Missing sentences to classify: {len(missing)}")

    if missing:
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
        from mtob.rule_selection import get_rule_classifier

        model, tokenizer = get_rule_classifier(args.model_name)
        sentences = list(dict.fromkeys(pair[source_key] for pair in missing))
        applications = classify(
            sentences, rules, model, tokenizer, args.batch_size, args.direction
        )
        repaired = format_cache(missing, rules, applications, args.direction)
        existing.extend(repaired)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "all.json"
    output.write_text(
        json.dumps(merge_entries(existing), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
