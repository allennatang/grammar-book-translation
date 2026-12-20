"""Dictionary and parallel-example retrieval helpers."""

import numpy as np
import pylcs

from .types import DictionaryEntry, DictionaryMatch, Example, ParallelDataMatch, Rule


def _top_matches(word: str, entries: list[dict], key: str, k: int) -> list[int]:
    queries = [f" {entry[key]} " for entry in entries]
    scores = np.array(pylcs.lcs_string_of_list(f" {word} ", queries))
    return [int(index) for index in np.argpartition(scores, -k)[-k:]]


def retrieve_words(
    words: list[str], wordlist: list[DictionaryEntry], k: int = 2,
    source_language: str = "english",
) -> list[DictionaryMatch]:
    matches = []
    for word in words:
        for index in _top_matches(word, wordlist, source_language, k):
            matches.append({"input_word": word, **wordlist[index]})
    return matches


def retrieve_parallel_examples(
    words: list[str], parallel_data: list[Example], k: int = 2,
    source_language: str = "english", exclude_source: str | None = None,
) -> list[ParallelDataMatch]:
    key = "original" if source_language == "english" else "translation"
    if exclude_source is not None:
        normalized_source = " ".join(exclude_source.casefold().split())
        parallel_data = [
            example for example in parallel_data
            if " ".join(example[key].casefold().split()) != normalized_source
        ]
    if not parallel_data:
        return []
    matches = []
    for word in words:
        for index in _top_matches(word, parallel_data, key, k):
            matches.append({"input_word": word, **parallel_data[index]})
    return matches


def retrieve_rules_cached(sentence: str, cached_rules: dict[str, list[Rule]]) -> list[Rule]:
    return cached_rules.get(sentence, [])
