#!/usr/bin/env python3
"""Translate with the entire Kalamang grammar book as context."""

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CHUNK_SIZE = 100


def read_examples(path: Path, direction: str) -> list[tuple[str, str | None]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Input JSON must be a list")
    examples = []
    for row in rows:
        if isinstance(row, str):
            examples.append((row, None))
        elif isinstance(row, dict):
            if direction == "ke":
                # Held-out KE files put the source in original and mask translation.
                sentence = (
                    row.get("original") if row.get("ground_truth") else row.get("translation")
                )
                ground_truth = row.get("ground_truth") or row.get("original")
            else:
                sentence = row.get("original") or row.get("en")
                ground_truth = row.get("ground_truth") or row.get("translation")
            if sentence:
                examples.append((sentence, ground_truth))
    return examples


def make_prompt(book: str, sentence: str, direction: str) -> tuple[str, str]:
    source, target = (
        ("English", "Kalamang") if direction == "ek" else ("Kalamang", "English")
    )
    system = (
        f"You are a professional translation engine. You translate from {source} "
        f"to {target}. Provide ONLY the translation and no explanation."
    )
    user = (
        f"Kalamang grammar book:\n{book}\nEnd of grammar book.\n\n"
        f"Translate the following sentence from {source} to {target}:\n{sentence}\n\n"
        f"{target} translation:"
    )
    return system, user


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--direction", choices=("ek", "ke"), default="ek")
    parser.add_argument(
        "--book-path",
        type=Path,
        default=ROOT / "data/resources/grammar_book.txt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    from mtob.pipeline import generate
    from mtob.rule_selection import get_rule_classifier

    examples = read_examples(args.input_file, args.direction)
    if not examples:
        raise ValueError("No English sentences found in the input")
    book = args.book_path.read_text(encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chunks = [
        examples[start:start + CHUNK_SIZE]
        for start in range(0, len(examples), CHUNK_SIZE)
    ]
    model_tokenizer = None
    results = []

    for index, chunk in enumerate(chunks, start=1):
        checkpoint = args.output.with_name(
            f"{args.output.stem}_chunk_{index}{args.output.suffix}"
        )
        if checkpoint.exists():
            chunk_results = json.loads(checkpoint.read_text(encoding="utf-8"))
            if [row.get("source") for row in chunk_results] != [row[0] for row in chunk]:
                raise ValueError(f"Checkpoint does not match input: {checkpoint}")
            print(f"Reused {checkpoint}", flush=True)
        else:
            if not args.debug and model_tokenizer is None:
                model_tokenizer = get_rule_classifier(args.model_name)
            chunk_results = []
            with tqdm(
                total=len(chunk),
                desc=f"Chunk {index}/{len(chunks)}",
                unit="sentence",
            ) as progress:
                for start in range(0, len(chunk), args.batch_size):
                    batch = chunk[start:start + args.batch_size]
                    prompts = [
                        make_prompt(book, sentence, args.direction)
                        for sentence, _ in batch
                    ]
                    translations = (
                        ["<<TESTING>>"] * len(batch)
                        if args.debug
                        else generate(
                            prompts,
                            args.model_name,
                            args.max_new_tokens,
                            model_tokenizer=model_tokenizer,
                        )
                    )
                    for (sentence, ground_truth), translation in zip(batch, translations):
                        result = {
                            "source": sentence,
                            "prompt": [prompts[0][0], f"[Full book: {args.book_path}]"],
                            "translation": translation,
                        }
                        if ground_truth:
                            result["ground_truth"] = ground_truth
                        chunk_results.append(result)
                    progress.update(len(batch))
            temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
            temporary.write_text(
                json.dumps(chunk_results, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(checkpoint)
            print(f"Saved {checkpoint}", flush=True)
        results.extend(chunk_results)

    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
