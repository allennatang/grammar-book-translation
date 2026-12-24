#!/usr/bin/env python3
"""Generate translations with a base model or fine-tuned adapter and save evaluator-compatible JSON."""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtob.finetuning.data import make_prompt, read_json_records
from mtob.finetuning.trainer import load_causal_tokenizer, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--test-file", type=Path, help="Defaults to data/splits/test_examples_<direction>.json")
    parser.add_argument("--output", type=Path, help="Defaults to results/finetune/<run>/predictions.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base-model", action="store_true", help="Load the original weights without an adapter")
    mode.add_argument("--adapter-dir", type=Path, help="Override the adapter directory saved in the config")
    parser.add_argument("--empty-on-missing-final", action="store_true",
                        help="Count missing GPT-OSS final answers as empty translations")
    args = parser.parse_args()
    if args.base_model and not args.output:
        parser.error("--base-model requires --output to keep adapter predictions separate")
    config = read_config(args.config)
    direction = config["direction"]
    test_file = args.test_file or (
        ROOT / config["test_file"] if direction == "zh2za"
        else ROOT / f"data/splits/test_examples_{direction}.json"
    )
    output = args.output or Path(config["output_dir"]) / "predictions.json"

    from peft import AutoPeftModelForCausalLM, AutoPeftModelForSeq2SeqLM
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    seq2seq = config.get("architecture") == "seq2seq"
    is_gpt_oss = config["model_name"].lower().startswith("openai/gpt-oss-")
    languages = {}
    if seq2seq:
        languages = dict(src_lang=config["source_lang"], tgt_lang=config["target_lang"])
    if args.base_model:
        model_dir = config["model_name"]
        model_class = AutoModelForSeq2SeqLM if seq2seq else AutoModelForCausalLM
    else:
        model_dir = args.adapter_dir or Path(config["output_dir"])
        model_class = AutoPeftModelForSeq2SeqLM if seq2seq else AutoPeftModelForCausalLM
    if args.base_model and not seq2seq:
        tokenizer = load_causal_tokenizer(model_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, **languages)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model_class.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None,
        device_map="auto",
    )
    model.eval()
    generation_kwargs = {}
    if seq2seq and direction == "zh2za":
        generation_kwargs["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids(config["target_lang"])
    results = []
    for row in read_json_records(test_file):
        if not isinstance(row, dict) or "big-bench-canary" in row:
            continue
        source = row["translation"] if direction == "ke" else row["original"]
        reference = row.get("ground_truth")
        if seq2seq:
            inputs = tokenizer(source, return_tensors="pt", truncation=True).to(model.device)
        else:
            prompt_kwargs = {"enable_thinking": False} if "qwen" in config["model_name"].lower() else {}
            if is_gpt_oss:
                prompt_kwargs["reasoning_effort"] = config["reasoning_effort"]
            prompt = make_prompt(tokenizer, source, direction, **prompt_kwargs)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=direction != "zh2za").to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                **generation_kwargs,
                max_new_tokens=config.get("max_new_tokens", 512 if is_gpt_oss else 128),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        tokens = generated[0] if seq2seq else generated[0, inputs["input_ids"].shape[1]:]
        if is_gpt_oss:
            # Only score the Harmony final channel, never intermediate reasoning.
            response = tokenizer.decode(tokens, skip_special_tokens=False)
            _, marker, final = response.rpartition("<|channel|>final<|message|>")
            if not marker:
                message = f"Missing final channel for test example {len(results) + 1}"
                if not args.empty_on_missing_final:
                    raise ValueError(message)
                print(f"WARNING: {message}. Scoring as empty.", file=sys.stderr)
                final = ""
            prediction = final.split("<|", 1)[0].strip()
        else:
            prediction = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        record = {"source": source, "translation": prediction}
        if reference:
            record["ground_truth"] = reference
        results.append(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} predictions to {output}")


if __name__ == "__main__":
    main()
