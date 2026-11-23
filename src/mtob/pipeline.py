""" This script implements the pipeline to translate one sentence.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from .data import load_all_resources
from .prompting import make_prompt
from .retrieval import retrieve_parallel_examples, retrieve_rules_cached, retrieve_words
from .rule_selection import retrieve_rules

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Args:
    sentence: str = ""
    model_name: str = "Qwen/Qwen3.8-27B"
    direction: Literal["ke", "ek"] = "ek"
    wordlist_path: str = str(PROJECT_ROOT / "data/resources/wordlist.json")
    parallel_data_path: str = str(PROJECT_ROOT / "data/splits/train_examples.json")
    rules_path: str = str(PROJECT_ROOT / "data/resources/zhuangrules/data/kalamang/code_rules_eng2kgv.json")
    cached_rule_scores_path: str = str(PROJECT_ROOT / "data/rule_caches/xlr_mtob")
    n_words: int = 2
    n_sentences: int = 2
    use_wordlist: bool = True
    use_reference_sentences: bool = True
    use_rules: bool = True
    use_cached_rules: bool = True
    include_rule_code: bool = False
    refusal_rerun: bool = False
    max_new_tokens: int = 128
    debug: bool = False


def generate(prompts: list[tuple[str, str]], model_name: str, max_new_tokens: int, model_tokenizer=None) -> list[str]:
    if model_tokenizer:
        model, tokenizer = model_tokenizer
    else:
        from .rule_selection import get_rule_classifier
        model, tokenizer = get_rule_classifier(model_name)

    # Ensure tokenizer has a padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_prompts = []
    for system_p, user_p in prompts:
        if getattr(tokenizer, "chat_template", None):
            p = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_p},
                    {"role": "user", "content": user_p},
                ],
                tokenize=False,
                add_generation_prompt=True,
                **({"enable_thinking": False} if "qwen" in model_name.lower() else {}),
            )
        else:
            p = f"{system_p}\n\n{user_p}"
        model_prompts.append(p)

    inputs = tokenizer(model_prompts, return_tensors="pt", padding=True).to(model.device)
    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            # instruct mode parameters
            do_sample=True,
            temperature=0.7,
            top_p=0.80,
            top_k=20,
            repetition_penalty=1.0,
        )

    outputs = tokenizer.batch_decode(
        generated[:, input_length:], skip_special_tokens=True
    )
    return [out.strip() for out in outputs]


def prepare_sentence(sentence: str, args: Args, resources) -> dict:
    wordlist, parallel_data, cached_rules, rules = resources
    words = sentence.strip().replace(".", "").replace(",", "").split()
    source_language = "kalamang" if args.direction == "ke" else "english"

    word_examples = retrieve_words(
        words, wordlist, args.n_words, source_language
    )
    reference_examples = (
        retrieve_parallel_examples(
            words,
            parallel_data,
            args.n_sentences,
            source_language,
        )
        if args.use_reference_sentences
        else []
    )
    rule_examples = []
    if args.use_rules:
        if args.use_cached_rules:
            rule_examples = retrieve_rules_cached(sentence, cached_rules)
        else:
            rule_examples = retrieve_rules(sentence, rules, args.model_name)

    prompt_tuple = make_prompt(
        source=sentence,
        wordlist_examples=word_examples,
        reference_sentence_examples=reference_examples,
        rules=rule_examples,
        direction=args.direction,
        use_wordlist=args.use_wordlist,
        use_reference_sentences=args.use_reference_sentences,
        use_rules=args.use_rules,
        include_rule_code=args.include_rule_code,
        refusal_rerun=args.refusal_rerun,
    )
    return {
        "source": sentence,
        "prompt": prompt_tuple,
        "word_examples": word_examples,
        "reference_sentence_examples": reference_examples,
        "rules": rule_examples,
    }


def run_pipeline(args: Args, model_tokenizer=None, resources=None) -> dict:
    resources = resources or load_all_resources(args)
    result = prepare_sentence(args.sentence, args, resources)
    result["translation"] = (
        "<<TESTING>>" if args.debug else generate(
            [result["prompt"]], args.model_name, args.max_new_tokens,
            model_tokenizer=model_tokenizer,
        )[0]
    )
    return result


def run_pipeline_batch(sentences: list[str], args: Args, model_tokenizer=None, resources=None) -> list[dict]:
    resources = resources or load_all_resources(args)
    batch_results = [prepare_sentence(sentence, args, resources) for sentence in sentences]

    # Perform batch generation
    prompts = [res["prompt"] for res in batch_results]
    translations = (
        ["<<TESTING>>"] * len(prompts) if args.debug else
        generate(prompts, args.model_name, args.max_new_tokens, model_tokenizer=model_tokenizer)
    )

    for i in range(len(batch_results)):
        batch_results[i]["translation"] = translations[i]

    return batch_results
