#!/usr/bin/env python3
"""Run ZhuangRules translation experiments.

ZhuangRules cross-validation:

  python scripts/run_translation_zhuang.py \
    --dataset zhuangrules --direction zh2za --model Qwen/Qwen3.8-27B

Chinese FLORES+ translation using a cached rule selection:

  python scripts/run_translation_zhuang.py \
    --dataset flores --direction zh2za --model Qwen/Qwen3.8-27B \
    --rule-cache data/rule_caches/flores_zhuang/cmn_Hans \
    --output results/flores_zhuang/flores_cmn_Hans_dev_to_za.json
"""

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def normalized(text: str) -> str:
    return " ".join(str(text).casefold().split())


def same_source(left: str, right: str) -> bool:
    return normalized(left) == normalized(right)


def load_zhuangrules(path: Path, rules_path: Path):
    raw_rules = json.loads(path.read_text(encoding="utf-8"))
    grouped = {}
    words = []
    for rule in raw_rules:
        for index, example in enumerate(rule["examples"]):
            row = {
                "za": example["za"],
                "zh": example["zh"],
                "related_words": example.get("related_words", {}),
                "type": example.get("type"),
                "id": example.get(
                    "test_instance_id", f"{rule['rule_id']}-example-{index}"
                ),
                "rule_id": rule["rule_id"],
            }
            if row["type"] == "word/phrase":
                words.append(row)
            elif row["type"] == "sentence":
                key = (row["za"], row["zh"])
                if key not in grouped:
                    grouped[key] = {**row, "rule_ids": []}
                grouped[key]["rule_ids"].append(rule["rule_id"])
    return list(grouped.values()), words, json.loads(rules_path.read_text(encoding="utf-8"))


def load_flores(config: str):
    from datasets import load_dataset

    dataset = load_dataset("openlanguagedata/flores_plus", config)
    return [
        {
            "id": f"flores_plus-{split}-{row['id']}",
            "zh": row["text"],
            "split": split,
        }
        for split, rows in dataset.items()
        for row in rows
        if split == "dev"
        and row["iso_639_3"] == "cmn"
        and row["iso_15924"] == "Hans"
    ]


def folds(items: list[dict], count: int, seed: int):
    ordered = sorted(items, key=lambda item: (item["za"], item["zh"]))
    offset = seed % len(ordered) if ordered else 0
    ordered = ordered[offset:] + ordered[:offset]
    result = [[] for _ in range(count)]
    for index, item in enumerate(ordered):
        result[index % count].append(item)
    return result


def similarity(source: str, candidate: str) -> float:
    return SequenceMatcher(None, source.casefold(), candidate.casefold()).ratio()


def top_examples(source, examples, source_key, k):
    examples = [
        example for example in examples
        if not same_source(source, example[source_key])
    ]
    return sorted(
        examples,
        key=lambda item: similarity(source, item[source_key]),
        reverse=True,
    )[:k]


def make_prompt(source, parallel_examples, word_examples, rules, direction, n_sentences, n_words):
    source_key, target_key = (
        ("za", "zh") if direction == "za2zh" else ("zh", "za")
    )
    source_label, target_label = (
        ("壮语", "汉语") if direction == "za2zh" else ("汉语", "壮语")
    )
    prompt = (
        f"# 壮语是中国的一门少数民族语言。你是一名语言学家，请根据给出的信息将{source_label}短语或句子翻译成{target_label}。"
        "你的回答应该只包含翻译结果，不要包含任何其他额外信息。\n\n"
    )
    for rule in rules:
        prompt += "# 以下是一条关于壮语的语法规则：\n" + rule["description"] + "\n\n"

    examples = top_examples(source, parallel_examples, source_key, n_sentences)
    examples += top_examples(source, word_examples, source_key, n_words)
    if examples:
        prompt += (
            f"# 请仿照样例，参考给出的词汇和语法，将{source_label}短语或句子翻译成{target_label}。\n\n"
        )
        for example in examples:
            prompt += f"## {source_label}例句或词语：{example[source_key]}\n"
            prompt += f"## {target_label}翻译：{example[target_key]}\n\n"

    prompt += f"## 请将下面的{source_label}短语或句子翻译成{target_label}：{source}\n"
    prompt += f"## 所以，该{source_label}短语或句子完整的{target_label}翻译是："
    return prompt


def load_rule_cache(path: Path, rules: list[dict], source_key: str):
    paths = [path] if path.is_file() else [path / "all.json"]
    if not paths[0].is_file():
        paths = sorted(path.glob("chunk_*.json"))
    if not paths:
        raise FileNotFoundError(f"No rule-cache chunks found at {path}")
    rules_by_id = {rule["rule_id"]: rule for rule in rules}
    matches = {}
    for cache_path in paths:
        for entry in json.loads(cache_path.read_text(encoding="utf-8")):
            try:
                rule = rules_by_id[entry["id"]]
            except KeyError as error:
                raise ValueError(
                    f"Unknown rule ID in cache {cache_path}: {error.args[0]}"
                ) from error
            for example in entry["examples"]:
                if source_key in example:
                    matches.setdefault(example[source_key], []).append(rule)
    return matches


def generate(prompts, model_name, batch_size, model_tokenizer=None, description="Translating"):
    from mtob.pipeline import generate as generate_batch
    from mtob.rule_selection import get_rule_classifier

    model_tokenizer = model_tokenizer or get_rule_classifier(model_name)
    translations = []
    with tqdm(total=len(prompts), desc=description, unit="sentence") as progress:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            translations.extend(
                generate_batch(batch, model_name, 128, model_tokenizer=model_tokenizer)
            )
            progress.update(len(batch))
    return translations, model_tokenizer


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_zhuangrules(args):
    data_dir = ROOT / "data/resources/zhuangrules/data"
    examples, words, rules = load_zhuangrules(
        data_dir / "zhuangrules_v0.json",
        args.rules_path or data_dir / "code_grammars" / f"code_grammars_{args.direction}.json",
    )
    if args.rule_cache is None:
        args.rule_cache = ROOT / "data/rule_caches/zhuangrules" / args.direction / "all.json"
    source_key = "za" if args.direction == "za2zh" else "zh"
    cached_rules = load_rule_cache(args.rule_cache, rules, source_key)
    if args.debug:
        examples = examples[:4]
    split_folds = folds(examples, args.folds, args.seed)
    output_dir = args.output_dir or ROOT / "results/zhuang_cv" / args.direction
    output_dir.mkdir(parents=True, exist_ok=True)
    model_tokenizer = None
    conditions = args.condition or [
        "zero_shot", "parabook", "parabook_w", "parabook_r", "parabook_w_r"
    ]
    for fold_index, test in enumerate(split_folds):
        output_path = output_dir / f"fold_{fold_index + 1}.json"
        if output_path.exists():
            continue
        train = [item for index, fold in enumerate(split_folds) if index != fold_index for item in fold]
        prompts = []
        jobs = []
        for item in test:
            for condition in conditions:
                uses_words = condition in {"parabook_w", "parabook_w_r"}
                uses_rules = condition in {"parabook_r", "parabook_w_r"}
                rules_for_prompt = cached_rules.get(item[source_key], []) if uses_rules else []
                prompts.append((
                    "你是一名专业的翻译引擎。请在汉语和壮语之间进行翻译，只输出翻译结果。",
                    make_prompt(
                        item[source_key],
                        [] if condition == "zero_shot" else train,
                        words if uses_words else [],
                        rules_for_prompt,
                        args.direction,
                        args.n_sentences,
                        args.n_words,
                    ),
                ))
                jobs.append((item, condition, len(rules_for_prompt)))
        translations, model_tokenizer = generate(
            prompts, args.model_name, args.batch_size, model_tokenizer,
            description=f"Fold {fold_index + 1}/{len(split_folds)}",
        )
        output = []
        for (item, condition, rule_count), translation in zip(jobs, translations):
            output.append({
                "fold": fold_index + 1,
                "condition": condition,
                "source": item[source_key],
                "ground_truth": item["zh" if source_key == "za" else "za"],
                "translation": translation,
                "example_id": item["id"],
                "rule_ids": item["rule_ids"],
                "retrieved_rule_count": rule_count,
            })
        write_json(output_path, output)
    merged = []
    for fold_index in range(len(split_folds)):
        path = output_dir / f"fold_{fold_index + 1}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing fold output: {path}")
        merged.extend(json.loads(path.read_text(encoding="utf-8")))
    write_json(args.output or output_dir / "all_translations.json", merged)


def run_flores(args):
    data_dir = ROOT / "data/resources/zhuangrules/data"
    rules_path = args.rules_path or data_dir / "code_grammars/code_grammars_zh2za.json"
    parallel_examples, words, rules = load_zhuangrules(
        data_dir / "zhuangrules_v0.json", rules_path
    )
    flores = load_flores(args.config)
    if not flores:
        raise ValueError(
            f"No FLORES Chinese rows found for config {args.config!r}; "
            "check the dataset configuration and language-code filter."
        )
    args.rule_cache = args.rule_cache or ROOT / "data/rule_caches/flores_zhuang" / args.config
    cached_rules = load_rule_cache(args.rule_cache, rules, "zh")
    missing = [row["zh"] for row in flores if row["zh"] not in cached_rules]
    if missing:
        print(
            f"Warning: {args.rule_cache} has no rule entry for {len(missing)} "
            "FLORES sentences; treating them as having zero applicable rules."
        )
    if args.debug:
        flores = flores[:4]
    output = args.output or ROOT / "results/flores_zhuang" / f"flores_{args.config}_dev_to_za.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    chunks = [flores[start : start + args.chunk_size] for start in range(0, len(flores), args.chunk_size)]
    checkpoints = [output.with_name(f"{output.stem}_chunk_{i}{output.suffix}") for i in range(1, len(chunks) + 1)]
    model_tokenizer = None
    for index, chunk in enumerate(chunks, start=1):
        checkpoint = checkpoints[index - 1]
        if checkpoint.exists():
            continue
        prompts = []
        jobs = []
        conditions = args.condition or ["parabook_w_r"]
        for row in chunk:
            for condition in conditions:
                uses_words = condition in {"parabook_w", "parabook_w_r"}
                uses_rules = condition in {"parabook_r", "parabook_w_r"}
                rules_for_prompt = cached_rules.get(row["zh"], []) if uses_rules else []
                prompts.append((
                    "你是一名专业的翻译引擎。请将汉语翻译成壮语，只输出翻译结果。",
                    make_prompt(
                        row["zh"],
                        [] if condition == "zero_shot" else parallel_examples,
                        words if uses_words else [],
                        rules_for_prompt,
                        "zh2za",
                        args.n_sentences,
                        args.n_words,
                    ),
                ))
                jobs.append((row, condition, len(rules_for_prompt)))
        translations, model_tokenizer = generate(
            prompts, args.model_name, args.batch_size, model_tokenizer,
            description=f"Chunk {index}/{len(chunks)}",
        )
        results = []
        for (row, condition, rule_count), translation in zip(jobs, translations):
            results.append({
                "source": row["zh"],
                "translation": translation,
                "split": row["split"],
                "example_id": row["id"],
                "condition": condition,
                "retrieved_rule_count": rule_count,
            })
        write_json(checkpoint, results)
    results = []
    for checkpoint in checkpoints:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing chunk output: {checkpoint}")
        results.extend(json.loads(checkpoint.read_text(encoding="utf-8")))
    write_json(output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("zhuangrules", "flores"), required=True)
    parser.add_argument("--direction", choices=("za2zh", "zh2za"), default="za2zh")
    parser.add_argument("--config", default="cmn_Hans")
    parser.add_argument("--model", "--model-name", dest="model_name", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-sentences", type=int, default=2)
    parser.add_argument("--n-words", type=int, default=2)
    parser.add_argument("--condition", action="append", choices=(
        "zero_shot", "parabook", "parabook_w", "parabook_r", "parabook_w_r"
    ))
    parser.add_argument("--rules-path", type=Path)
    parser.add_argument("--rule-cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.chunk_size < 1 or args.folds < 2:
        parser.error("batch-size and chunk-size must be positive; folds must be at least 2")
    if args.dataset == "flores" and args.direction != "zh2za":
        parser.error("FLORES currently supports only --direction zh2za")
    if args.output and args.output_dir:
        parser.error("Use only one of --output and --output-dir")
    if args.dataset == "zhuangrules":
        run_zhuangrules(args)
    else:
        run_flores(args)


if __name__ == "__main__":
    main()
