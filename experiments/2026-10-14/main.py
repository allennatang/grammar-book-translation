import json
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pylcs
import torch
from common import (
    CachedRulesEntry,
    DictionaryEntry,
    DictionaryMatch,
    Example,
    ParallelDataMatch,
    Rule,
)
from tap import Tap
from transformers import AutoModelForCausalLM, AutoTokenizer


class Args(Tap):
    wordlist_path: str = "resources/wordlist.json"
    parallel_data_path: str = "splits/train_examples.json"
    rules_path: str = "resources/zhuangrules/data/kalamang/code_rules_eng2kgv.json"
    cached_rule_scores_path: str = (
        "resources/zhuangrules/data/kalamang/kalamang_rules_all.json"
    )

    model_name: str  # e.g. Qwen/Qwen2.5-0.5B
    seed: int = 42
    temperature: float = 0.0
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    num_beams: int = 5
    max_new_tokens: int = 100


def retrieve_words(
    words: list[str], wordlist: list[DictionaryEntry], k=2, source_language="english"
) -> list[DictionaryMatch]:
    matches: list[DictionaryMatch] = []
    queries = [f" {entry[source_language]} " for entry in wordlist]

    for word in words:
        lcs_lengths = np.array(pylcs.lcs_string_of_list(f" {word} ", queries))
        indices = np.argpartition(lcs_lengths, -k)[-k:]
        for index in indices:
            index_item: int = index.item()
            entry = wordlist[index_item]
            matches.append({"input_word": word, **entry})

    return matches


def retrieve_parallel_examples(
    words: list[str], parallel_data: list[Example], k=2, source_language="english"
) -> list[ParallelDataMatch]:
    matches: list[ParallelDataMatch] = []
    key = "original" if source_language == "english" else "translation"
    queries = [f" {entry[key]} " for entry in parallel_data]

    for word in words:
        lcs_lengths = np.array(pylcs.lcs_string_of_list(f" {word} ", queries))
        indices = np.argpartition(lcs_lengths, -k)[-k:]
        for index in indices:
            index_item: int = index.item()
            entry = parallel_data[index_item]
            matches.append({"input_word": word, **entry})

    return matches


def retrieve_rules_cached(
    sentence: str, cached_rules: dict[str, list[Rule]]
) -> list[Rule]:
    print(sentence)

    return cached_rules.get(sentence, [])


def get_rule_classifier(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    return model, tokenizer


def ask_llm_rule_applies(sentence: str, rule: Rule, model_name: str) -> bool:
    prompt = (
        "Kalamang is a minority language of Indonesia. You are a linguist, and "
        "the following is a grammar rule for the Kalamang language. You are given "
        "an English phrase or sentence to translate into Kalamang; please check "
        "whether this rule applies in the translation process. Your answer should "
        'only contain whether the rule needs to be applied ("yes" or "no"), and '
        "no other additional information.\n\n"
        "## Grammar Rule:\n"
        f"### Description of the Grammar Rule: {rule['description']}\n\n"
        f"### Code for the Grammar Rule: {rule['code']}\n\n"
        "## Please check the following English phrase or sentence and determine "
        "whether the grammar rule needs to be applied in the translation:\n"
        f"### English phrase or sentence: {sentence}"
    )
    model, tokenizer = get_rule_classifier(model_name)
    if "qwen" in model_name.lower():
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False # disable thinking?
        )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]
    generated = model.generate(
        **inputs, max_new_tokens=3, do_sample=False
    )  # switched to 1 to run locally

    answer = tokenizer.decode(generated[0][input_length:], skip_special_tokens=True)
    answer = answer.strip().rstrip(".").upper()
    if answer not in {"YES", "NO"}:
        raise ValueError(f"Expected YES or NO from rule classifier, got {answer!r}")
    return answer == "YES"


def retrieve_rules(sentence: str, rules: list[Rule], model_name: str) -> list[Rule]:
    relevant_rules = [
        rule for rule in rules if ask_llm_rule_applies(sentence, rule, model_name)
    ]
    return relevant_rules


def load_all_resources(
    args: Args,
) -> tuple[list[DictionaryEntry], list[Example], dict[str, list[Rule]], list[Rule]]:
    with open(args.wordlist_path, "r") as f:
        wordlist = json.load(f)
        wordlist: dict[str, str] = wordlist["ek"]
        wordlist: list[DictionaryEntry] = [
            {"english": k, "kalamang": v} for k, v in wordlist.items()
        ]

    with open(args.parallel_data_path, "r") as f:
        parallel_data: list[Example] = json.load(f)
        # for some reason entry 0 is big-bench-canary?
        parallel_data = parallel_data[1:]

    with open(args.rules_path, "r") as f:
        rules: list[Rule] = json.load(f)

    with open(args.cached_rule_scores_path, "r") as f:
        rules_cache: list[CachedRulesEntry] = json.load(f)

    code_rules_by_sentence: dict[str, list[Rule]] = defaultdict(list)
    rules_id_idx_map = {}
    for i, rule in enumerate(rules):
        rules_id_idx_map[rule["rule_id"]] = i

    for entry in rules_cache:
        for example in entry["examples"]:
            english_sentence = example["eng"]
            rule = rules[rules_id_idx_map[entry["id"]]]
            code_rules_by_sentence[english_sentence].append(rule)

    return wordlist, parallel_data, code_rules_by_sentence, rules


def main():
    args = Args().parse_args()
    wordlist, parallel_data, code_rules_by_sentence, rules = load_all_resources(args)

    test = [ask_llm_rule_applies("The man is dead.", rule, args.model_name) for rule in rules[:5]]
    print(len(test))
    print(test)


def retrieve_data(
    sentence: str,
    wordlist: dict[str, str],
    parallel_data: list[Example],
    rule: list[Rule],
):
    wordlist_examples = []
    parallel_examples = []
    rule_examples = []


if __name__ == "__main__":
    main()
