#!/usr/bin/env python3
"""Run either the current retrieval pipeline or the historical baseline."""

import argparse
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_examples(path: Path, direction: str) -> list[tuple[str, str | None]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of sentences or example objects")
    source_key = "translation" if direction == "ke" else "original"
    examples = []
    for item in data:
        if isinstance(item, str):
            examples.append((item, None))
        elif isinstance(item, dict):
            sentence = item.get(source_key)
            if sentence:
                examples.append((sentence, item.get("ground_truth")))
    return examples


def run_retrieval(argv: list[str]) -> None:
    from mtob.data import load_all_resources
    from mtob.pipeline import run_pipeline_batch
    from mtob.rule_selection import get_rule_classifier

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sentence", action="append", help="Sentence to translate; repeat for a batch")
    source.add_argument("--input-file", type=Path, help="JSON list of sentences or MTOB examples")
    parser.add_argument("--direction", choices=("ke", "ek"), default="ek")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, help="Write results as JSON (default: stdout)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--words-per-token", type=int, default=2)
    parser.add_argument("--reference-sentences-per-token", type=int, default=2)
    parser.add_argument("--no-reference-sentences", action="store_true")
    parser.add_argument("--no-rules", action="store_true")
    parser.add_argument("--no-cached-rules", action="store_true")
    parser.add_argument("--include-rule-code", action="store_true")
    parser.add_argument("--refusal-rerun", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--wordlist-path", type=Path, default=ROOT / "data/resources/wordlist.json")
    parser.add_argument("--parallel-data-path", type=Path, default=ROOT / "data/splits/train_examples.json")
    parser.add_argument("--rules-path", type=Path, default=ROOT / "data/resources/zhuangrules/data/kalamang/code_rules_eng2kgv.json")
    parser.add_argument("--cached-rule-scores-path", type=Path, default=ROOT / "data/resources/zhuangrules/data/kalamang/kalamang_rules_all.json")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    examples = (
        [(sentence, None) for sentence in args.sentence]
        if args.sentence
        else read_examples(args.input_file, args.direction)
    )
    sentences = [sentence for sentence, _ in examples]
    if not sentences:
        raise ValueError("No sentences found in the selected input")

    pipeline_args = SimpleNamespace(
        model_name=args.model_name,
        direction=args.direction,
        words_per_token=args.words_per_token,
        reference_sentences_per_token=args.reference_sentences_per_token,
        include_rule_code=args.include_rule_code,
        refusal_rerun=args.refusal_rerun,
        max_new_tokens=args.max_new_tokens,
        debug=args.debug,
        wordlist_path=args.wordlist_path,
        parallel_data_path=args.parallel_data_path,
        rules_path=args.rules_path,
        cached_rule_scores_path=args.cached_rule_scores_path,
        use_reference_sentences=not args.no_reference_sentences,
        use_rules=not args.no_rules,
        use_cached_rules=not args.no_cached_rules,
    )
    resources = load_all_resources(pipeline_args)
    model_tokenizer = None if args.debug else get_rule_classifier(args.model_name)

    results = []
    for start in range(0, len(sentences), args.batch_size):
        batch = sentences[start:start + args.batch_size]
        results.extend(run_pipeline_batch(
            batch, pipeline_args, model_tokenizer=model_tokenizer, resources=resources
        ))
    for result, (_, ground_truth) in zip(results, examples):
        if ground_truth:
            result["ground_truth"] = ground_truth
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--engine", choices=("retrieval", "baseline"), default="retrieval")
    known, remaining = parser.parse_known_args()
    if known.engine == "baseline":
        sys.argv = [str(ROOT / "src/mtob/baselines/main.py"), *remaining]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        run_retrieval(remaining)


if __name__ == "__main__":
    main()
