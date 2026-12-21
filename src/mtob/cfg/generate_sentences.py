"""Generate English–Kalamang pairs with python generate_sentences.py 10 --seed 65."""

import argparse
import random
from collections import Counter

from nltk import CFG, Tree

if __package__:
    from . import get_words
else:
    import get_words


GRAMMAR_PATH = get_words.ENGLISH_GRAMMAR_PATH
VERB_CATEGORIES = {
    get_words.VERB_TAGS["intransitive"]: "V_intr",
    get_words.VERB_TAGS["transitive"]: "V_tr",
    get_words.VERB_TAGS["ditransitive"]: "V_ditr",
}

# grammar_book.txt, lines 4008–4037. Use the spellings in the reviewed lexicon.
RECIPIENT_MARKERS = {
    "naunak": "=at",
    "kama": "=at",
    "kiempanait": "=at",
    "parein": "=konggo",
}


def load_lexicons():
    """Keep alternative translations in file order within each grammatical category."""
    nouns = {}
    verbs = {category: {} for category in VERB_CATEGORIES.values()}
    for entry, word in get_words.matching_entries(get_words.NOUN_TRANSLATIONS_PATH, {"n"}):
        nouns.setdefault(word, []).append(entry["kalamang"])
    for entry, word in get_words.matching_entries(get_words.VERB_TRANSLATIONS_PATH, VERB_CATEGORIES):
        category = VERB_CATEGORIES[entry["english_pos"]]
        verbs[category].setdefault(word, []).append(entry["kalamang"])
    return nouns, verbs


def inflect_third_person(lemma):
    """Return the third-person singular form for a generated subject."""
    irregular_forms = {"do": "does", "go": "goes", "have": "has"}
    if lemma in irregular_forms:
        return irregular_forms[lemma]
    if lemma.endswith("y") and len(lemma) > 1 and lemma[-2] not in "aeiou":
        return lemma[:-1] + "ies"
    if lemma.endswith("s"):
        return lemma[:-1] + "sses"
    if lemma.endswith(("x", "z", "ch", "sh", "o")):
        return lemma + "es"
    return lemma + "s"


def inflect_verb_phrase(verb):
    words = verb.split()
    words[0] = inflect_third_person(words[0])
    return " ".join(words)


def fix_article(det, noun):
    """Correct the indefinite article based on the noun."""

    if noun[0].isupper():
        return "the"

    if det in ("a", "an"):
        return "an" if noun[0].lower() in "aeiou" else "a"

    return det


def sample_cfg(grammar, rng, cfactor=0.25):
    """Sample a tree, discounting productions already on the current branch."""
    counts = Counter()

    def expand(symbol):
        if isinstance(symbol, str):
            return symbol

        rules = grammar.productions(lhs=symbol)
        if not rules:
            raise ValueError(f"No productions for nonterminal {symbol}")
        weights = [cfactor ** counts[rule] for rule in rules]
        rule = rng.choices(rules, weights=weights, k=1)[0]

        counts[rule] += 1
        try:
            children = [expand(child) for child in rule.rhs()]
            return Tree(symbol.symbol(), children)
        finally:
            counts[rule] -= 1

    return expand(grammar.start())


def translate_np(np, nouns, rng):
    """Realize Det N in English and just the noun in Kalamang."""
    det, noun = np.leaves()
    return f"{fix_article(det, noun)} {noun}", rng.choice(nouns[noun])


def translate_intransitive(subject, verb):
    return f"{subject} {verb}"


def translate_transitive(subject, verb, obj):
    return f"{subject} {obj}=at {verb}"


def translate_ditransitive(subject, verb, recipient, theme):
    marker = RECIPIENT_MARKERS[verb]
    return f"{subject} {theme}=at {recipient}{marker} {verb}"


TRANSLATORS = {
    "V_intr": translate_intransitive,
    "V_tr": translate_transitive,
    "V_ditr": translate_ditransitive,
}


def translate_tree(tree, nouns, verbs, rng):
    subject_np, vp = tree
    category = vp[0].label()
    verb = vp[0][0]
    subject_en, subject_ka = translate_np(subject_np, nouns, rng)
    verb_ka = rng.choice(verbs[category][verb])

    # Keep objects in English order until the Kalamang translator assigns roles.
    objects = [translate_np(np, nouns, rng) for np in vp[1:]]
    english = " ".join([subject_en, inflect_verb_phrase(verb), *(en for en, ka in objects)])
    kalamang = TRANSLATORS[category](subject_ka, verb_ka, *(ka for en, ka in objects))
    return english, kalamang


def generate_sentences(n=10, seed=None):
    """Generate English sentences and their Kalamang translations"""

    if n < 0:
        raise ValueError("n must be non-negative")

    rng = random.Random(seed)

    # English-to-Kalamang dictionaries
    nouns, verbs = load_lexicons()

    # Load English CFG
    grammar = CFG.fromstring(
        GRAMMAR_PATH.read_text(encoding="utf-8")
    )

    # Keep nouns and verbs with Kalamang equivalents
    rules = []

    for rule in grammar.productions():
        category = rule.lhs().symbol()

        if category == "N" and rule.rhs()[0] not in nouns:
            continue

        if category in verbs and rule.rhs()[0] not in verbs[category]:
            continue

        rules.append(rule)

    grammar = CFG(grammar.start(), rules)

    return [
        translate_tree(sample_cfg(grammar, rng), nouns, verbs, rng)
        for _ in range(n)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", nargs="?", type=int, default=10,
                        help="number of sentence pairs to generate (default: 10)")
    parser.add_argument("--seed", type=int, default=65, help="seed for repeatable output")
    args = parser.parse_args()

    for index, (english, kalamang) in enumerate(
        generate_sentences(args.n, seed=args.seed), start=1
    ):
        print(f"{index}. EN: {english}")
        print(f"   KA: {kalamang}")

if __name__ == "__main__":
    main()
