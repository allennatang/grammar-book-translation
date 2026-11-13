"""Load the benchmark resources used by the translation pipeline."""

import json
from collections import defaultdict

from .types import CachedRulesEntry, DictionaryEntry, Example, Rule


def load_all_resources(args):
    with open(args.wordlist_path, encoding="utf-8") as file:
        raw_wordlist = json.load(file)["ek"]
    wordlist: list[DictionaryEntry] = [
        {"english": english, "kalamang": kalamang}
        for english, kalamang in raw_wordlist.items()
    ]

    with open(args.parallel_data_path, encoding="utf-8") as file:
        parallel_data: list[Example] = json.load(file)
    # The first row is the benchmark canary, not a translation example.
    parallel_data = parallel_data[1:]

    with open(args.rules_path, encoding="utf-8") as file:
        rules: list[Rule] = json.load(file)
    with open(args.cached_rule_scores_path, encoding="utf-8") as file:
        rules_cache: list[CachedRulesEntry] = json.load(file)

    rules_by_id = {rule["rule_id"]: rule for rule in rules}
    cached_rules: dict[str, list[Rule]] = defaultdict(list)
    for entry in rules_cache:
        rule = rules_by_id[entry["id"]]
        for example in entry["examples"]:
            cached_rules[example["eng"]].append(rule)

    return wordlist, parallel_data, dict(cached_rules), rules
