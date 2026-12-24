"""Train a chat-tuned causal language model on MTOB parallel examples."""

import json
import inspect
import math
import random
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from .data import load_parallel_file, load_synthetic_pairs, tokenize_pairs


class TranslationCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = [feature["labels"] for feature in features]
        batch = self.tokenizer.pad(
            [{key: value for key, value in feature.items() if key != "labels"} for feature in features],
            padding=True,
            return_tensors="pt",
        )
        max_length = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([label + [-100] * (max_length - len(label)) for label in labels])
        return batch


def read_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required = {"model_name", "direction", "train_file", "output_dir"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(sorted(missing))}")
    return config


def load_causal_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.chat_template is None and model_name == "meta-llama/Llama-2-7b-hf":
        # Single system/user turn, with an optional training completion.
        tokenizer.chat_template = (
            "{{ bos_token + '[INST] <<SYS>>\\n' + messages[0]['content'] "
            "+ '\\n<</SYS>>\\n\\n' + messages[1]['content'] + ' [/INST]' }}"
            "{% if messages|length > 2 %}{{ ' ' + messages[2]['content'] + ' ' + eos_token }}{% endif %}"
        )
    if tokenizer.chat_template is None and model_name == "meta-llama/Llama-3.1-8B":
        # The base Llama checkpoint has no chat template. Use the native Llama 3
        # message markers so its SFT data matches the format used by Instruct.
        tokenizer.chat_template = (
            "{{- bos_token }}"
            "{% for message in messages %}"
            "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] + '<|eot_id|>' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
            "{% endif %}"
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def train(config_path: str | Path) -> None:
    config = read_config(config_path)
    model_name = config["model_name"]
    tokenizer = load_causal_tokenizer(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    if config.get("use_lora", True):
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.get("lora_r", 16),
            lora_alpha=config.get("lora_alpha", 32),
            lora_dropout=config.get("lora_dropout", 0.05),
            target_modules=config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        ))
        model.print_trainable_parameters()

    max_length = config.get("max_length", 512)
    # Use an explicit validation file when supplied; otherwise reserve a stable
    # portion of the original corpus. Synthetic examples are training-only.
    original_pairs = load_parallel_file(config["train_file"], config["direction"])
    validation_file = config.get("validation_file")
    if config.get("validation_fraction") == 0 and not validation_file:
        train_pairs, validation_pairs = original_pairs, []
    elif validation_file:
        train_pairs = original_pairs
        validation_pairs = load_parallel_file(validation_file, config["direction"])
    else:
        indices = list(range(len(original_pairs)))
        random.Random(config.get("seed", 65)).shuffle(indices)
        validation_count = max(1, round(len(indices) * config.get("validation_fraction", 0.1)))
        validation_indices = set(indices[:validation_count])
        validation_pairs = [pair for i, pair in enumerate(original_pairs) if i in validation_indices]
        train_pairs = [pair for i, pair in enumerate(original_pairs) if i not in validation_indices]
    train_pairs.extend(
        load_synthetic_pairs(config.get("synthetic_train_file"), config["direction"])
    )
    template_args = {"reasoning_effort": config.get("reasoning_effort")}
    train_data = tokenize_pairs(tokenizer, train_pairs, config["direction"], max_length, **template_args)
    validation_data = tokenize_pairs(tokenizer, validation_pairs, config["direction"], max_length, **template_args) if validation_pairs else None
    if config["direction"] == "zh2za" and len(train_data) != len(train_pairs):
        raise ValueError("Prompt truncation removed Zhuang training examples")

    training_args = dict(
        output_dir=config["output_dir"],
        num_train_epochs=config.get("num_train_epochs", 3),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=config.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        learning_rate=config.get("learning_rate", 2.0e-4),
        weight_decay=config.get("weight_decay", 0.01),
        logging_steps=config.get("logging_steps", 10),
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
    if config.get("gradient_checkpointing"):
        training_args.update(gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    supported_args = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in supported_args:
        training_args["warmup_ratio"] = config.get("warmup_ratio", 0.03)
    else:
        batch_size = config.get("per_device_train_batch_size", 4)
        accumulation = config.get("gradient_accumulation_steps", 4)
        updates_per_epoch = math.ceil(math.ceil(len(train_data) / batch_size) / accumulation)
        total_updates = updates_per_epoch * config.get("num_train_epochs", 3)
        training_args["warmup_steps"] = round(total_updates * config.get("warmup_ratio", 0.03))
    if "evaluation_strategy" not in supported_args and "eval_strategy" in supported_args:
        training_args["eval_strategy"] = training_args.pop("evaluation_strategy")
    args = TrainingArguments(**training_args)
    trainer_args = dict(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=TranslationCollator(tokenizer),
    )
    trainer_tokenizer_arg = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
    trainer_args[trainer_tokenizer_arg] = tokenizer
    trainer = Trainer(**trainer_args)
    resume_from_checkpoint = config.get("resume_from_checkpoint")
    if resume_from_checkpoint is True:
        resume_from_checkpoint = get_last_checkpoint(config["output_dir"])
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model()
    tokenizer.save_pretrained(config["output_dir"])
    run_info = {**config, "train_examples": len(train_pairs), "validation_examples": len(validation_pairs)}
    Path(config["output_dir"], "run_config.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
