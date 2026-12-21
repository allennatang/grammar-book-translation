import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORDLIST_PATH = HERE.parents[2] / "data" / "resources" / "wordlist.json"
NOUN_TRANSLATIONS_PATH = HERE / "noun_translations.json"
VERB_TRANSLATIONS_PATH = HERE / "verb_translations.json"
GRAMMAR_PATH = HERE / "kalamang_grammar.cfg"
ENGLISH_GRAMMAR_PATH = HERE / "english_grammar.cfg"
NOUNS_START = "# BEGIN generated noun rules"
NOUNS_END = "# END generated noun rules"

VERBS_START = "# BEGIN generated verb rules"
VERBS_END = "# END generated verb rules"

TR_VERBS_START = "# BEGIN generated transitive verb rules"
TR_VERBS_END = "# END generated transitive verb rules"

IT_VERBS_START = "# BEGIN generated intransitive verb rules"
IT_VERBS_END = "# END generated intransitive verb rules"

DT_VERBS_START = "# BEGIN generated ditransitive verb rules"
DT_VERBS_END = "# END generated ditransitive verb rules"

ENGLISH_NOUNS_START = "# BEGIN generated English noun rules"
ENGLISH_NOUNS_END = "# END generated English noun rules"
ENGLISH_TR_VERBS_START = "# BEGIN generated English transitive verb rules"
ENGLISH_TR_VERBS_END = "# END generated English transitive verb rules"

ENGLISH_IT_VERBS_START = "# BEGIN generated English intransitive verb rules"
ENGLISH_IT_VERBS_END = "# END generated English intransitive verb rules"

ENGLISH_DT_VERBS_START = "# BEGIN generated English ditransitive verb rules"
ENGLISH_DT_VERBS_END = "# END generated English ditransitive verb rules"


def get_words_by_part_of_speech(part_of_speech):
    """Return words matching a part-of-speech code in the project wordlist."""
    with WORDLIST_PATH.open(encoding="utf-8") as f:
        data = json.load(f)

    return {
        word: entry[1]
        for word, entry in data["ke"].items()
        if entry and entry[0] == part_of_speech
    }


def matching_entries(path, tags):
    """Yield matching entries and English terminals from a reviewed file.

    A terminal override replaces the original gloss. Null excludes the entry.
    """
    with path.open(encoding="utf-8") as source:
        for entry in json.load(source):
            pos = entry["english_pos"]
            if pos not in tags or pos != entry["kalamang_pos"]:
                continue
            terminal = entry.get("terminal", entry["english"])
            if terminal:
                for word in terminal.split(";"):
                    if word.strip():
                        yield entry, word.strip()


def matching_translations(path, tags):
    for entry, word in matching_entries(path, tags):
        yield entry["english_pos"], word


def get_english_nouns():
    """Only common nouns tagged n in both languages can follow Det."""
    return {word for _, word in matching_translations(NOUN_TRANSLATIONS_PATH, {"n"})}


def get_nouns():
    """Return the Kalamang noun dictionary."""
    return get_words_by_part_of_speech("n")


VERB_TAGS = {"intransitive": "vi", "transitive": "vt", "ditransitive": "dv"}


def get_verbs(verb_type):
    """Return Kalamang verbs of the specified category."""
    if verb_type == "general":
        return get_words_by_part_of_speech("v")
    if verb_type not in VERB_TAGS:
        raise ValueError(f"Invalid verb type: {verb_type}")
    return get_words_by_part_of_speech(VERB_TAGS[verb_type])


def get_english_verbs(verb_type):
    """Return English terminals tagged with the requested type in both languages."""
    if verb_type not in VERB_TAGS:
        raise ValueError(f"Invalid verb type: {verb_type}")
    tag = VERB_TAGS[verb_type]
    return {word for _, word in matching_translations(VERB_TRANSLATIONS_PATH, {tag})}


def replace_section(grammar_text, start_marker, end_marker, rule):
    """Replace a marked grammar section, allowing safe repeated generation."""
    # print(f"Searching for: {start_marker!r} in {grammar_text}")
    start = grammar_text.index(start_marker)
    end = grammar_text.index(end_marker, start) + len(end_marker)
    section = f"{start_marker}\n{rule}\n{end_marker}"
    return grammar_text[:start] + section + grammar_text[end:]


def update_grammar(noun_dict, dt_verb_dict, it_verb_dict, tr_verb_dict):
    """Write noun and verb lexical rules to kalamang_grammar.cfg."""
    grammar_text = GRAMMAR_PATH.read_text(encoding="utf-8")
    # Group ditransitives by recipient marking (grammar_book.txt, lines 4008–4037).
    entries = json.loads(VERB_TRANSLATIONS_PATH.read_text(encoding="utf-8"))
    markers = {e["kalamang"]: e["recipient_marker"] for e in entries if e["kalamang_pos"] == "dv"}
    groups = {"=at": [], "=konggo": []}
    for word in dt_verb_dict:
        groups[markers[word]].append(json.dumps(word, ensure_ascii=False))

    dv_rules = []
    for category, marker in (("DV_at", "=at"), ("DV_loc", "=konggo")):
        if groups[marker]:
            dv_rules.append(f"{category} -> " + " | ".join(groups[marker]))
    grammar_text = replace_section(grammar_text, DT_VERBS_START, DT_VERBS_END, "\n".join(dv_rules))

    for category, words, start_marker, end_marker in (
        ("N", noun_dict, NOUNS_START, NOUNS_END),
        ("IT", it_verb_dict, IT_VERBS_START, IT_VERBS_END),
        ("TR", tr_verb_dict, TR_VERBS_START, TR_VERBS_END)
    ):
        terminals = " | ".join(
            json.dumps(word, ensure_ascii=False) for word in words
        )
        rule = f"{category} -> {terminals}" if terminals else f"# No {category} words found"
        grammar_text = replace_section(grammar_text, start_marker, end_marker, rule)

    GRAMMAR_PATH.write_text(grammar_text, encoding="utf-8")


def update_english_grammar(noun_entries, dt_verbs, it_verbs, tr_verbs):
    """Write English lexical rules, preserving the manually edited JSON."""
    def production(category, entries):
        if not entries:
            raise ValueError(f"No English entries for {category}")
        terminals = " | ".join(
            json.dumps(word, ensure_ascii=False) for word in sorted(entries, key=lambda word: (word.casefold(), word))
        )
        return f"{category} -> {terminals}"

    grammar_text = ENGLISH_GRAMMAR_PATH.read_text(encoding="utf-8")
    for category, entries, start_marker, end_marker in (
        ("N", noun_entries, ENGLISH_NOUNS_START, ENGLISH_NOUNS_END),
        ("V_intr", it_verbs, ENGLISH_IT_VERBS_START, ENGLISH_IT_VERBS_END),
        ("V_tr", tr_verbs, ENGLISH_TR_VERBS_START, ENGLISH_TR_VERBS_END),
        ("V_ditr", dt_verbs, ENGLISH_DT_VERBS_START, ENGLISH_DT_VERBS_END),
    ):
        grammar_text = replace_section(
            grammar_text, start_marker, end_marker, production(category, entries)
        )
    ENGLISH_GRAMMAR_PATH.write_text(grammar_text, encoding="utf-8")


if __name__ == "__main__":

    # Update Kalamang grammar
    nouns = get_nouns()
    dt_verbs = get_verbs("ditransitive")
    it_verbs = get_verbs("intransitive")
    tr_verbs = get_verbs("transitive")
    update_grammar(nouns, dt_verbs, it_verbs, tr_verbs)
    print(f"Wrote {len(nouns)} nouns, {len(dt_verbs)} ditransitive verbs, {len(it_verbs)} intransitive verbs, {len(tr_verbs)} transitive verbs to {GRAMMAR_PATH}")

    # Update English grammar
    english_nouns = get_english_nouns()
    english_dt_verbs = get_english_verbs("ditransitive")
    english_it_verbs = get_english_verbs("intransitive")
    english_tr_verbs = get_english_verbs("transitive")
    update_english_grammar(
        english_nouns, english_dt_verbs, english_it_verbs, english_tr_verbs
    )
    print(
        f"Wrote {len(english_nouns)} English nouns, "
        f"{len(english_dt_verbs)} ditransitive verbs, "
        f"{len(english_it_verbs)} intransitive verbs, "
        f"{len(english_tr_verbs)} transitive verbs to {ENGLISH_GRAMMAR_PATH}"
    )
