#!/usr/bin/env python3
"""Cache ZhuangRules rule selection for Chinese FLORES+ sentences.

The cache contains only FLORES sentence metadata and selected rule IDs. It
does not store or use a target translation.

Example:

  python scripts/cache_flores_zhuang_rules.py \
    --model-name Qwen/Qwen3.8-27B \
    --output data/rule_caches/flores_zhuang/zho_Hans.json \
    --batch-size 2
"""

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_flores_zhuang import load_flores
from run_zhuang_cv import load_data


def classify(sentences, rules, model, tokenizer, batch_size):
    from mtob.rule_selection import ask_llm_rule_applies

    jobs = [(sentence, rule) for sentence in sentences for rule in rules]
    selected = {sentence: [] for sentence in sentences}
    with tqdm(total=len(jobs), desc="Caching Zhuang rules", unit="pair") as progress:
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start : start + batch_size]
            answers = ask_llm_rule_applies(
                [sentence for sentence, _ in batch],
                [rule for _, rule in batch],
                model_tokenizer=(model, tokenizer),
                language_name="Zhuang",
                source_language="Chinese",
                target_language="Zhuang",
            )
            for (sentence, rule), applies in zip(batch, answers):
                if applies:
                    selected[sentence].append(rule["rule_id"])
            progress.update(len(batch))
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="zho_Hans")
    parser.add_argument("--model-name", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.chunk_size < 1:
        parser.error("--batch-size and --chunk-size must be at least 1")

    args.output = args.output or (
        ROOT / "data/rule_caches/flores_zhuang" / f"{args.config}.json"
    )
    examples_path = ROOT / "data/resources/zhuangrules/data/zhuangrules_v0.json"
    rules_path = (
        ROOT / "data/resources/zhuangrules/data/code_grammars/code_grammars_zh2za.json"
    )
    _, _, rules = load_data(examples_path, rules_path)
    flores = load_flores(args.config)
    chunks = [
        flores[start : start + args.chunk_size]
        for start in range(0, len(flores), args.chunk_size)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoints = [
        args.output.with_name(f"{args.output.stem}_chunk_{i}{args.output.suffix}")
        for i in range(1, len(chunks) + 1)
    ]
    pending = [
        (index, chunk)
        for index, chunk in enumerate(chunks, start=1)
        if args.overwrite or not checkpoints[index - 1].exists()
    ]

    if pending:
        from mtob.rule_selection import get_rule_classifier

        model, tokenizer = get_rule_classifier(args.model_name)
        for index, chunk in pending:
            sentences = list(dict.fromkeys(row["zh"] for row in chunk))
            selected = classify(
                sentences, rules, model, tokenizer, args.batch_size
            )
            output = checkpoints[index - 1]
            payload = [
                {
                    "id": row["id"],
                    "zh": row["zh"],
                    "split": row["split"],
                    "rule_ids": selected[row["zh"]],
                }
                for row in chunk
            ]
            temporary = output.with_suffix(output.suffix + ".tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(output)
            print(f"Saved {output}")

    results = []
    for checkpoint in checkpoints:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing cache checkpoint: {checkpoint}")
        results.extend(json.loads(checkpoint.read_text(encoding="utf-8")))
    payload = {
        "config": args.config,
        "model_name": args.model_name,
        "rules_path": str(rules_path),
        "sentences": results,
    }
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(f"Saved {args.output} ({len(results)} sentences)")


if __name__ == "__main__":
    main()
