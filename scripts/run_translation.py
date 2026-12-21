#!/usr/bin/env python3
"""Run translation pipeline to generate fine-tuning data

python scripts/run_translation.py \
  --input-file data/splits/xlr_mtob/train_full_parallel.json \
  --direction ek \
  --model-name Qwen/Qwen3.8-27B \
  --cached-rule-scores-path data/rule_caches/xlr_mtob

Translate all 100 XLR-MTOB English-to-Kalamang test sentences with its cache:

python scripts/run_translation.py \
  --input-file data/splits/xlr_mtob/test_examples_ek_full.json \
  --direction ek \
  --model-name Qwen/Qwen3.8-27B \
  --cached-rule-scores-path data/rule_caches/xlr_mtob_test

Translate all FLORES+ English sentences (dev and devtest) with its cache:

python scripts/run_translation.py \
  --input-file data/splits/xlr_mtob/flores_dev_examples_en-gn.json \
  --direction ek \
  --model-name Qwen/Qwen3.8-27B \
  --cached-rule-scores-path data/rule_caches/flores_plus

python scripts/run_translation.py \
  --input-file data/splits/xlr_mtob/flores_devtest_examples_en-gn.json \
  --direction ek \
  --model-name Qwen/Qwen3.8-27B \
  --cached-rule-scores-path data/rule_caches/flores_plus

Add --no-rules or --include-rule-code for the other rule ablations. Output paths
are generated from the model, dataset, split, direction, and retrieval settings.
Pass --output to override the generated path.

  --no-rules
  --include-rule-code
"""

import argparse
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CHUNK_SIZE = 100


def generated_output_path(args) -> Path:
    if args.input_file:
        stem = args.input_file.stem
        if stem.startswith("flores_devtest"):
            dataset, split = "flores_plus", "devtest"
        elif stem.startswith("flores_dev"):
            dataset, split = "flores_plus", "dev"
        elif stem == "train_full_parallel":
            dataset, split = "xlr_mtob", "train"
        else:
            dataset, split = args.input_file.parent.name, stem
    else:
        dataset, split = "sentences", "batch" if len(args.sentence) > 1 else "single"

    if args.no_rules:
        ablation = "no_rules"
    elif args.include_rule_code:
        ablation = "rules_with_code"
    else:
        ablation = "rules"
    if not args.no_rules:
        ablation += "_cached" if not args.no_cached_rules else "_live"

    n_words = 0 if args.no_wordlist else args.n_words
    n_sentences = 0 if args.no_reference_sentences else args.n_sentences
    filename = f"{args.direction}_{ablation}_n_words={n_words}_n_sentences={n_sentences}_max={args.max_new_tokens}.json"
    model = args.model_name.replace("/", "_")
    return ROOT / "results" / model / dataset / split / filename


def read_examples(path: Path, direction: str) -> list[tuple[str, str | None]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of sentences or example objects")
    examples = []
    for item in data:
        if isinstance(item, str):
            examples.append((item, None))
        elif isinstance(item, dict):
            if direction == "ke":
                # Held-out KE files put the source in original and mask translation.
                sentence = (
                    item.get("original") if item.get("ground_truth") else item.get("translation")
                )
                ground_truth = item.get("ground_truth") or item.get("original")
            else:
                sentence = item.get("original") or item.get("en")
                ground_truth = item.get("ground_truth") or item.get("translation")
            if sentence:
                examples.append((sentence, ground_truth))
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
    parser.add_argument("--model-name", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--output", type=Path, help="Override the generated result path")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-words", type=int, default=2)
    parser.add_argument("--n-sentences", type=int, default=2)
    parser.add_argument("--no-wordlist", action="store_true")
    parser.add_argument("--no-reference-sentences", action="store_true")
    parser.add_argument("--no-rules", action="store_true")
    parser.add_argument("--no-cached-rules", action="store_true")
    parser.add_argument("--include-rule-code", action="store_true")
    parser.add_argument("--refusal-rerun", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--wordlist-path", type=Path, default=ROOT / "data/resources/wordlist.json")
    parser.add_argument("--parallel-data-path", type=Path, default=ROOT / "data/splits/train_examples.json")
    parser.add_argument("--rules-path", type=Path)
    parser.add_argument("--cached-rule-scores-path", type=Path)
    args = parser.parse_args(argv)
    args.cached_rule_scores_path = args.cached_rule_scores_path or ROOT / (
        "data/rule_caches/xlr_mtob"
        if args.direction == "ek"
        else "data/rule_caches/xlr_mtob_ke"
    )
    args.rules_path = args.rules_path or ROOT / (
        "data/resources/zhuangrules/data/kalamang/code_rules_eng2kgv.json"
        if args.direction == "ek"
        else "data/resources/zhuangrules/data/kalamang/code_rules_kgv2eng.json"
    )
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    args.output = args.output or generated_output_path(args)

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
        n_words=args.n_words,
        n_sentences=args.n_sentences,
        use_wordlist=not args.no_wordlist,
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chunks = [
        examples[start:start + CHUNK_SIZE]
        for start in range(0, len(examples), CHUNK_SIZE)
    ]
    checkpoints = [
        args.output.with_name(f"{args.output.stem}_chunk_{index}{args.output.suffix}")
        for index in range(1, len(chunks) + 1)
    ]
    pending = any(not checkpoint.exists() for checkpoint in checkpoints)
    resources = load_all_resources(pipeline_args) if pending else None
    model_tokenizer = None
    results = []
    for index, (chunk_examples, checkpoint) in enumerate(
        zip(chunks, checkpoints), start=1
    ):
        if checkpoint.exists():
            chunk_results = json.loads(checkpoint.read_text(encoding="utf-8"))
            expected_sources = [sentence for sentence, _ in chunk_examples]
            if [result.get("source") for result in chunk_results] != expected_sources:
                raise ValueError(f"Checkpoint does not match input: {checkpoint}")
            print(f"Reused {checkpoint}", flush=True)
        else:
            chunk_results = []
            chunk_sentences = [sentence for sentence, _ in chunk_examples]
            with tqdm(
                total=len(chunk_sentences),
                desc=f"Chunk {index}/{len(chunks)}",
                unit="sentence",
                file=sys.stdout,
                dynamic_ncols=True,
            ) as progress:
                progress.refresh()
                if not args.debug and model_tokenizer is None:
                    progress.set_postfix_str("loading model", refresh=True)
                    model_tokenizer = get_rule_classifier(args.model_name)
                    progress.set_postfix_str("", refresh=True)
                for start in range(0, len(chunk_sentences), args.batch_size):
                    batch = chunk_sentences[start:start + args.batch_size]
                    chunk_results.extend(run_pipeline_batch(
                        batch,
                        pipeline_args,
                        model_tokenizer=model_tokenizer,
                        resources=resources,
                    ))
                    progress.update(len(batch))
                    progress.refresh()
            for result, (_, ground_truth) in zip(chunk_results, chunk_examples):
                if ground_truth:
                    result["ground_truth"] = ground_truth
            temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
            temporary.write_text(
                json.dumps(chunk_results, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(checkpoint)
            print(f"Saved {checkpoint}", flush=True)
        results.extend(chunk_results)

    payload = json.dumps(results, indent=2, ensure_ascii=False)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(payload + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Saved {args.output}")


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
