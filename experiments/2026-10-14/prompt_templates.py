from textwrap import dedent
from typing import Literal

from common import DictionaryMatch, ParallelDataMatch, Rule

TEMPLATES = {
    "ke": {
        "word": dedent("""
          To help with the translation, here is one of the closest entries to "{input_word}" in the Kalamang-English bilingual dictionary:
          Kalamang word: {kalamang}
          English translation: {english}"""),
        "reference_sentence": dedent("""
          To help with the translation, here is a translated sentence with words similar to "{input_word}" in a list of translated Kalamang-English reference sentences:
          Kalamang sentence: {translation}
          English translation: {original}"""),
        "prefix": "Kalamang is a language spoken on the Karas Islands in West Papua. Translate the following sentence from Kalamang to English: {source}",
        "suffix": dedent("""
          Now write the translation.
          Kalamang: {source}
          English translation:"""),
        "rule": "Relevant Kalamang grammar rule: {description}",
        "rule_code": "\nRule code:\n{code}",
    },
    "ek": {
        "word": dedent("""
          To help with the translation, here is one of the closest entries to "{input_word}" in the Kalamang-English bilingual dictionary:
          English word or phrase: {english}
          Kalamang translation: {kalamang}"""),
        "reference_sentence": dedent("""
          To help with the translation, here is a translated sentence with words similar to "{input_word}" in a list of translated Kalamang-English reference sentences:
          English sentence: {original}
          Kalamang translation: {translation}"""),
        "prefix": "Kalamang is a language spoken on the Karas Islands in West Papua. Translate the following sentence from English to Kalamang: {source}",
        "suffix": dedent("""
          Now write the translation.
          English: {source}
          Kalamang translation:"""),
        "rule": "Relevant Kalamang grammar rule: {description}",
        "rule_code": "\nRule code:\n{code}",
    },
}


def make_prompt(
    source: str,
    wordlist_examples: list[DictionaryMatch],
    reference_sentence_examples: list[ParallelDataMatch],
    rules: list[Rule],
    direction: Literal["ke", "ek"] = "ke",
    use_wordlist: bool = True,
    use_reference_sentences: bool = False,
    use_rules: bool = True,
    include_rule_code: bool = False,
    refusal_rerun: bool = False,  # use more aggresive suffix for when LLM refuses to give answer
) -> str:
    templates = TEMPLATES[direction]
    pieces = []
    if use_wordlist:
        pieces.extend(
            templates["word"].format(**example) for example in wordlist_examples
        )

    if use_rules:
        for rule in rules:
            rule_text = templates["rule"].format(**rule)
            if include_rule_code and rule.get("code"):
                rule_text += templates["rule_code"].format(**rule)
            pieces.append(rule_text)

    if use_reference_sentences:
        pieces.extend(
            templates["reference_sentence"].format(**example)
            for example in reference_sentence_examples
        )

    prefix = templates["prefix"].format(source=source)
    suffix = templates["suffix"].format(source=source)

    # Try to make sure the model gives an answer
    if refusal_rerun:
        suffix = suffix.replace(
            "Now write the translation.",
            "Now write the translation. If you are not sure what the translation should be, then give your best guess. Do not say that you do not speak Kalamang. If your translation is wrong, that is fine, but you have to provide a translation.",
        )

    return "\n".join([prefix, *pieces, suffix])
