#!/usr/bin/env python3
"""Generate translations with a fine-tuned adapter and save evaluator-compatible JSON."""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtob.finetuning.data import make_prompt, read_json_records
from mtob.finetuning.trainer import read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--test-file", type=Path, help="Defaults to data/splits/test_examples_<direction>.json")
    parser.add_argument("--output", type=Path, help="Defaults to results/finetune/<run>/predictions.json")
    parser.add_argument("--adapter-dir", type=Path, help="Override the adapter directory saved in the config")
    args = parser.parse_args()
    config = read_config(args.config)
    direction = config["direction"]
    test_file = args.test_file or ROOT / f"data/splits/test_examples_{direction}.json"
    output = args.output or Path(config["output_dir"]) / "predictions.json"

    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    model_dir = args.adapter_dir or Path(config["output_dir"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoPeftModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None,
        device_map="auto",
    )
    model.eval()
    results = []
    for row in read_json_records(test_file):
        if not isinstance(row, dict) or "big-bench-canary" in row:
            continue
        source = row["translation"] if direction == "ke" else row["original"]
        reference = row.get("ground_truth")
        prompt_kwargs = {"enable_thinking": False} if "qwen" in config["model_name"].lower() else {}
        prompt = make_prompt(tokenizer, source, direction, **prompt_kwargs)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=config.get("max_new_tokens", 128),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        prediction = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        record = {"source": source, "translation": prediction}
        if reference:
            record["ground_truth"] = reference
        results.append(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} predictions to {output}")


if __name__ == "__main__":
    main()
