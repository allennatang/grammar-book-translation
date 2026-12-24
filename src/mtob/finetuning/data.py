"""Load MTOB and synthetic parallel data for causal-LM fine-tuning."""

import json
from pathlib import Path
from typing import Any

from ..prompting import make_prompt as make_pipeline_prompt


def read_json_records(path: str | Path) -> list[dict[str, Any]]:
    """Read either a JSON array or JSON Lines file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list or JSONL records in {path}")
    return value


def _is_canary(row: dict[str, Any]) -> bool:
    return "big-bench-canary" in row


def load_parallel_file(path: str | Path, direction: str) -> list[tuple[str, str]]:
    """Load MTOB examples or generic {source,target} translation records."""
    if direction not in {"ek", "ke", "zh2za"}:
        raise ValueError("direction must be 'ek', 'ke' or 'zh2za'")
    pairs = []
    for index, row in enumerate(read_json_records(path)):
        if not isinstance(row, dict) or _is_canary(row):
            continue
        if "source" in row and "translation" in row:
            source, target = row["source"], row["translation"]
        elif "source" in row and "target" in row:
            source, target = row["source"], row["target"]
        elif "original" in row and "translation" in row:
            source, target = (row["original"], row["translation"]) if direction != "ke" else (row["translation"], row["original"])
        else:
            raise ValueError(f"Record {index} in {path} needs source/target or original/translation")
        if isinstance(source, str) and source.strip() and isinstance(target, str) and target.strip():
            pairs.append((source.strip(), target.strip()))
    if not pairs:
        raise ValueError(f"No usable parallel examples found in {path}")
    return pairs


def load_synthetic_pairs(
    files: str | Path | list[str | Path] | None, direction: str
) -> list[tuple[str, str]]:
    """Load one synthetic dataset or concatenate several datasets in order."""
    if files is None or files == "":
        return []
    if isinstance(files, (str, Path)):
        paths = [files]
    elif isinstance(files, list):
        paths = files
    else:
        raise TypeError("synthetic_train_file must be a path or a list of paths")

    pairs = []
    for path in paths:
        if not isinstance(path, (str, Path)):
            raise TypeError("Each synthetic_train_file entry must be a path")
        pairs.extend(load_parallel_file(path, direction))
    return pairs


def load_training_pairs(config: dict[str, Any]) -> list[tuple[str, str]]:
    """Load base examples and append optional synthetic dataset(s)."""
    direction = config["direction"]
    pairs = load_parallel_file(config["train_file"], direction)
    pairs.extend(load_synthetic_pairs(config.get("synthetic_train_file"), direction))
    return pairs


def _prompt_messages(source: str, direction: str) -> list[dict[str, str]]:
    if direction == "zh2za":
        return [
            {"role": "system", "content": (
                "You are a professional translation engine. You translate between Chinese and Zhuang.\n"
                "Provide ONLY the translation. Do not provide explanations, do not analyze the clues, "
                "and do not include any text other than the translation itself."
            )},
            {"role": "user", "content": f"Now write the translation.\nChinese: {source}\nZhuang translation:"},
        ]
    system_prompt, user_prompt = make_pipeline_prompt(
        source=source,
        wordlist_examples=[],
        reference_sentence_examples=[],
        rules=[],
        direction=direction,
        use_wordlist=False,
        use_reference_sentences=False,
        use_rules=False,
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def make_prompt(
    tokenizer,
    source: str,
    direction: str,
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Format a source with pipeline instructions and optional template controls."""
    messages = _prompt_messages(source, direction)
    template_kwargs = {}
    if reasoning_effort is not None:
        template_kwargs["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )


def tokenize_pairs(tokenizer, pairs: list[tuple[str, str]], direction: str, max_length: int, *, reasoning_effort=None):
    """Create prompt-completion examples and mask prompt tokens from the loss."""
    examples = []
    template_kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    if direction == "zh2za" and "qwen" in tokenizer.name_or_path.lower():
        template_kwargs["enable_thinking"] = False
    for source, target in pairs:
        prompt = make_prompt(tokenizer, source, direction, **template_kwargs)
        full = tokenizer.apply_chat_template(
            [
                *_prompt_messages(source, direction),
                {"role": "assistant", "content": target},
            ],
            tokenize=False,
            add_generation_prompt=False,
            **template_kwargs,
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
        encoded = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_length)
        labels = list(encoded["input_ids"])
        prompt_length = min(len(prompt_ids), len(labels))
        labels[:prompt_length] = [-100] * prompt_length
        if any(token != -100 for token in labels):
            examples.append({"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"], "labels": labels})
    if not examples:
        raise ValueError("All examples were truncated before the assistant response")
    return examples
