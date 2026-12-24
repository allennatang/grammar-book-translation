#!/usr/bin/env python3
"""Fine-tune NLLB with a seq2seq trainer using a YAML experiment config."""

import inspect
import json
import math
from pathlib import Path
import sys

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mtob.finetuning.data import load_parallel_file, load_synthetic_pairs


class TokenizedPairs(Dataset):
    def __init__(self, tokenizer, pairs, max_length, max_target_length):
        sources = [source for source, _ in pairs]
        targets = [target for _, target in pairs]
        encoded_sources = tokenizer(
            sources,
            max_length=max_length,
            truncation=True,
        )
        encoded_targets = tokenizer(
            text_target=targets,
            max_length=max_target_length,
            truncation=True,
        )
        self.examples = [
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
            for input_ids, attention_mask, labels in zip(
                encoded_sources["input_ids"],
                encoded_sources["attention_mask"],
                encoded_targets["input_ids"],
            )
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def train(config_path: str | Path) -> None:
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    required = {"model_name", "direction", "train_file", "output_dir", "source_lang", "target_lang"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(sorted(missing))}")
    if config["direction"] not in {"ek", "zh2za"}:
        raise ValueError("This NLLB training script supports ek and zh2za")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"],
        src_lang=config["source_lang"],
        tgt_lang=config["target_lang"],
    )
    tokenizer.src_lang = config["source_lang"]
    tokenizer.tgt_lang = config["target_lang"]
    model = AutoModelForSeq2SeqLM.from_pretrained(
        config["model_name"],
        torch_dtype=(
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else None
        ),
    )
    model.config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(config["target_lang"])

    if config.get("use_lora", True):
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=config.get("lora_r", 16),
                lora_alpha=config.get("lora_alpha", 32),
                lora_dropout=config.get("lora_dropout", 0.05),
                target_modules=config.get(
                    "target_modules", ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
                ),
            ),
        )
        model.print_trainable_parameters()

    original_pairs = load_parallel_file(config["train_file"], config["direction"])
    validation_file = config.get("validation_file")
    if config.get("validation_fraction") == 0 and not validation_file:
        train_pairs, validation_pairs = original_pairs, []
    elif validation_file:
        train_pairs = original_pairs
        validation_pairs = load_parallel_file(validation_file, config["direction"])
    else:
        raise ValueError("NLLB configs must provide a validation_file")
    train_pairs.extend(load_synthetic_pairs(config.get("synthetic_train_file"), config["direction"]))

    train_data = TokenizedPairs(
        tokenizer,
        train_pairs,
        config.get("max_length", 512),
        config.get("max_target_length", 512),
    )
    validation_data = TokenizedPairs(
        tokenizer,
        validation_pairs,
        config.get("max_length", 512),
        config.get("max_target_length", 512),
    ) if validation_pairs else None

    output_dir = config["output_dir"]
    training_args = dict(
        output_dir=output_dir,
        num_train_epochs=config.get("num_train_epochs", 5),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=config.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 8),
        learning_rate=config.get("learning_rate", 2e-4),
        weight_decay=config.get("weight_decay", 0.01),
        logging_steps=config.get("logging_steps", 5),
        save_strategy="epoch",
        evaluation_strategy="epoch" if validation_pairs else "no",
        load_best_model_at_end=bool(validation_pairs),
        metric_for_best_model="eval_loss" if validation_pairs else None,
        greater_is_better=False,
        save_total_limit=2,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=config.get("seed", 65),
        data_seed=config.get("seed", 65),
    )
    supported_args = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in supported_args:
        training_args["warmup_ratio"] = config.get("warmup_ratio", 0.03)
    else:
        batch_size = config.get("per_device_train_batch_size", 2)
        accumulation = config.get("gradient_accumulation_steps", 8)
        updates_per_epoch = math.ceil(math.ceil(len(train_data) / batch_size) / accumulation)
        total_updates = updates_per_epoch * config.get("num_train_epochs", 5)
        training_args["warmup_steps"] = round(total_updates * config.get("warmup_ratio", 0.03))
    if "evaluation_strategy" not in supported_args and "eval_strategy" in supported_args:
        training_args["eval_strategy"] = training_args.pop("evaluation_strategy")

    trainer_args = dict(
        model=model,
        args=TrainingArguments(**training_args),
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
    )
    trainer_tokenizer_arg = (
        "processing_class"
        if "processing_class" in inspect.signature(Trainer.__init__).parameters
        else "tokenizer"
    )
    trainer_args[trainer_tokenizer_arg] = tokenizer
    trainer = Trainer(**trainer_args)

    resume_from_checkpoint = config.get("resume_from_checkpoint")
    if resume_from_checkpoint is True:
        resume_from_checkpoint = get_last_checkpoint(output_dir)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    run_info = {
        **config,
        "architecture": "seq2seq",
        "train_examples": len(train_pairs),
        "validation_examples": len(validation_pairs),
    }
    Path(output_dir, "run_config.json").write_text(
        json.dumps(run_info, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to an NLLB experiment YAML file")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
