from typing import TypedDict


# resources
class DictionaryEntry(TypedDict):
    kalamang: str
    english: str


class Example(TypedDict):
    original: str
    translation: str
    url: str
    original_id: str


class Rule(TypedDict):
    rule_id: str
    description: str
    code: str


# cached rules
class CachedRulesExample(TypedDict):
    kgv: str
    eng: str
    description: str
    related_words: dict[str, str]
    id: str


class CachedRulesEntry(TypedDict):
    description: str
    examples: list[CachedRulesExample]
    id: str


# for matching
class DictionaryMatch(DictionaryEntry):
    input_word: str


class ParallelDataMatch(Example):
    input_word: str
