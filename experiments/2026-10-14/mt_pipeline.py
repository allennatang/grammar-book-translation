""" This script implements the pipeline to translate one sentence.
"""
import json
from typing import Literal

import torch
from main import (
    Args as ResourceArgs,
)
from main import (
    get_rule_classifier,
    load_all_resources,
    retrieve_parallel_examples,
    retrieve_rules,
    retrieve_rules_cached,
    retrieve_words,
)
from prompt_templates import make_prompt


class Args(ResourceArgs):
    sentence: str
    direction: Literal["ke", "ek"] = "ek"
    words_per_token: int = 2
    reference_sentences_per_token: int = 2
    use_reference_sentences: bool = True
    use_rules: bool = True
    use_cached_rules: bool = True
    include_rule_code: bool = False
    refusal_rerun: bool = False
    max_new_tokens: int = 128
    debug: bool = False


def generate(prompt: str, model_name: str, max_new_tokens: int, model_tokenizer=None) -> str:
    if model_tokenizer:
        model, tokenizer = model_tokenizer
    else:
        from main import get_rule_classifier
        model, tokenizer = get_rule_classifier(model_name)
    model_prompt = prompt
    if "qwen" in model_name.lower():
        model_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    inputs = tokenizer(model_prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return tokenizer.decode(
        generated[0][input_length:], skip_special_tokens=True
    ).strip()


def run_pipeline(args: Args, model_tokenizer=None) -> dict:
    wordlist, parallel_data, cached_rules, rules = load_all_resources(args)
    words = args.sentence.strip().replace(".", "").replace(",", "").split()
    source_language = "kalamang" if args.direction == "ke" else "english"

    word_examples = retrieve_words(
        words, wordlist, args.words_per_token, source_language
    )
    reference_examples = (
        retrieve_parallel_examples(
            words,
            parallel_data,
            args.reference_sentences_per_token,
            source_language,
        )
        if args.use_reference_sentences
        else []
    )
    rule_examples = []
    if args.use_rules:
        if args.use_cached_rules:
            rule_examples = retrieve_rules_cached(args.sentence, cached_rules)
        else:
            rule_examples = retrieve_rules(args.sentence, rules, args.model_name)

    prompt = make_prompt(
        source=args.sentence,
        wordlist_examples=word_examples,
        reference_sentence_examples=reference_examples,
        rules=rule_examples,
        direction=args.direction,
        use_reference_sentences=args.use_reference_sentences,
        use_rules=args.use_rules,
        include_rule_code=args.include_rule_code,
        refusal_rerun=args.refusal_rerun,
    )
    return {
        "source": args.sentence,
        "prompt": prompt,
        "translation": "<<TESTING>>"
        if args.debug
        else generate(prompt, args.model_name, args.max_new_tokens, model_tokenizer=model_tokenizer),
        "word_examples": word_examples,
        "reference_sentence_examples": reference_examples,
        "rules": rule_examples,
    }


def main() -> None:
    result = run_pipeline(Args().parse_args())
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
