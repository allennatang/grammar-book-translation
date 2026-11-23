import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORDLIST_PATH = HERE.parents[2] / "data" / "resources" / "wordlist.json"
GRAMMAR_PATH = HERE / "kalamang_grammar.cfg"
NOUNS_START = "# BEGIN generated noun rules"
NOUNS_END = "# END generated noun rules"
VERBS_START = "# BEGIN generated verb rules"
VERBS_END = "# END generated verb rules"


def get_words_by_part_of_speech(part_of_speech):
    """Return words matching a part-of-speech code in the project wordlist."""
    with WORDLIST_PATH.open(encoding="utf-8") as f:
        data = json.load(f)

    return {
        word: entry[1]
        for word, entry in data["ke"].items()
        if entry and entry[0] == part_of_speech
    }


def get_nouns():
    """Return the Kalamang noun dictionary."""
    return get_words_by_part_of_speech("n")


def get_verbs():
    """Return the Kalamang verb dictionary."""
    return get_words_by_part_of_speech("v")


def replace_section(grammar_text, start_marker, end_marker, rule):
    """Replace a marked grammar section, allowing safe repeated generation."""
    start = grammar_text.index(start_marker)
    end = grammar_text.index(end_marker, start) + len(end_marker)
    section = f"{start_marker}\n{rule}\n{end_marker}"
    return grammar_text[:start] + section + grammar_text[end:]


def update_grammar(noun_dict, verb_dict):
    """Write noun and verb lexical rules to kalamang_grammar.cfg."""
    grammar_text = GRAMMAR_PATH.read_text(encoding="utf-8")
    for category, words, start_marker, end_marker in (
        ("N", noun_dict, NOUNS_START, NOUNS_END),
        ("V", verb_dict, VERBS_START, VERBS_END),
    ):
        terminals = " | ".join(
            json.dumps(word, ensure_ascii=False) for word in words
        )
        rule = f"{category} -> {terminals}" if terminals else f"# No {category} words found"
        grammar_text = replace_section(grammar_text, start_marker, end_marker, rule)

    GRAMMAR_PATH.write_text(grammar_text, encoding="utf-8")


if __name__ == "__main__":
    nouns = get_nouns()
    verbs = get_verbs()
    update_grammar(nouns, verbs)
    print(f"Wrote {len(nouns)} nouns and {len(verbs)} verbs to {GRAMMAR_PATH}")
