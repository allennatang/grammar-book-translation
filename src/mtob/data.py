"""Load the benchmark resources used by the translation pipeline."""

import json
from collections import defaultdict
from pathlib import Path

from .types import CachedRulesEntry, DictionaryEntry, Example, Rule


def default_rules_path(direction: str) -> Path:
    filename = "code_rules_eng2kgv.json" if direction == "ek" else "code_rules_kgv2eng.json"
    return Path(__file__).resolve().parents[2] / "data/resources/zhuangrules/data/kalamang" / filename


def default_cache_path(direction: str) -> Path:
    name = "xlr_mtob" if direction == "ek" else "xlr_mtob_ke"
    return Path(__file__).resolve().parents[2] / "data/rule_caches" / name


def load_rule_cache(path) -> list[CachedRulesEntry]:
    path = Path(path)
    paths = [path] if path.is_file() else sorted(path.glob("chunk_*.json"))
    if not paths:
        raise FileNotFoundError(f"No rule-cache files found at {path}")
    ret: dict[str, CachedRulesEntry] = {}
    for p in paths:
        with p.open(encoding="utf-8") as f:
            entries: list[CachedRulesEntry] = json.load(f)
            for entry in entries:
                if entry["id"] not in ret:
                    ret[entry["id"]] = {
                        "id": entry["id"],
                        "description": entry["description"],
                        "examples": [],
                    }
                merged = ret[entry["id"]]
                merged["examples"].extend(entry["examples"])
    return list(ret.values())


def load_all_resources(args):
    direction = getattr(args, "direction", "ek")
    with open(args.wordlist_path, encoding="utf-8") as file:
        raw_wordlist = json.load(file)["ek"]
    wordlist: list[DictionaryEntry] = [
        {"english": english, "kalamang": kalamang}
        for english, kalamang in raw_wordlist.items()
    ]

    with open(args.parallel_data_path, encoding="utf-8") as file:
        parallel_data: list[Example] = json.load(file)
    if parallel_data and "big-bench-canary" in parallel_data[0]:
        parallel_data = parallel_data[1:]

    if getattr(args, "use_rules", True):
        rules_path = args.rules_path or default_rules_path(direction)
        with open(rules_path, encoding="utf-8") as file:
            rules: list[Rule] = json.load(file)
        rules_cache = load_rule_cache(
            getattr(args, "cached_rule_scores_path", None) or default_cache_path(direction)
        )
    else:
        rules, rules_cache = [], []

    rules_by_id = {rule["rule_id"]: rule for rule in rules}
    cached_rules: dict[str, list[Rule]] = defaultdict(list)
    source_key = "eng" if direction == "ek" else "kgv"
    for entry in rules_cache:
        rule = rules_by_id[entry["id"]]
        for example in entry["examples"]:
            cached_rules[example[source_key]].append(rule)

    return wordlist, parallel_data, dict(cached_rules), rules
