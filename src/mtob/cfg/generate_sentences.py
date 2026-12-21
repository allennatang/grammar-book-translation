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

# Only cross-language correspondences belong here. The target CFG supplies
# constituent order and selects the recipient construction for each verb.
TARGET_VERBS = {
    "V_intr": {"IT"},
    "V_tr": {"TR"},
    "V_ditr": {"DV_at", "DV_loc"},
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


def translate_tree(tree, nouns, verbs, rng, target_grammar):
    """Build a Kalamang tree from an English tree and POS-matched dictionaries."""
    subject, vp = tree
    verb = vp[0]
    category = verb.label()

    # Choose translations in source order, before rearranging the constituents.
    # Use grammatical roles so a recipient stays a recipient when objects move.
    def translate_noun(np):
        noun = next(child[0] for child in np if child.label() == "N")
        return rng.choice(nouns[noun])

    noun_by_role = {subject.label(): translate_noun(subject)}
    verb_ka = rng.choice(verbs[category][verb[0]])
    for obj in vp[1:]:
        noun_by_role[obj.label()] = translate_noun(obj)

    # Look up the translated verb's lexical production, e.g. DV_loc -> "parein".
    verb_labels = [
        rule.lhs() for rule in target_grammar.productions(rhs=verb_ka)
        if rule.lhs().symbol() in TARGET_VERBS[category]
    ]
    if len(verb_labels) != 1:
        raise ValueError(f"Expected one Kalamang verb class for {category} {verb_ka!r}")
    verb_symbol = verb_labels[0]

    def expand(symbol, role=None):
        """Follow the target CFG, filling each lexical slot with its translation."""
        if isinstance(symbol, str):
            return symbol

        label = symbol.symbol()
        rules = target_grammar.productions(lhs=symbol)
        if label == "VP":
            # The verb class selects the VP production, including object order.
            rules = [rule for rule in rules if verb_symbol in rule.rhs()]
        elif label == "N" or symbol == verb_symbol:
            word = noun_by_role[role] if label == "N" else verb_ka
            rules = [rule for rule in target_grammar.productions(rhs=word)
                     if rule.lhs() == symbol]
        elif label.startswith("NP_"):
            # Both recipient constructions correspond to the same English role.
            role = "NP_indirect" if label == "NP_indirect_loc" else label

        if len(rules) != 1:
            raise ValueError(f"Expected one matching production for {label}, got {len(rules)}")
        children = [expand(child, role) for child in rules[0].rhs()]
        return Tree(label, children)

    return expand(target_grammar.start())


def realize_english(tree):
    """Apply English morphology to a copy, preserving the sampled lemmas."""
    surface = tree.copy(deep=True)
    for node in surface.subtrees():
        if node.label().startswith("NP_"):
            det, noun = node
            det[0] = fix_article(det[0], noun[0])
        elif node.label() in TARGET_VERBS:
            node[0] = inflect_verb_phrase(node[0])
    return " ".join(surface.leaves())


def realize_kalamang(tree):
    """Attach clitics to their hosts while keeping separate nodes in the tree."""
    words = []
    for token in tree.leaves():
        if token.startswith("="):
            words[-1] += token
        else:
            words.append(token)
    return " ".join(words)


def tree_to_dict(tree):
    """Serialize a tree with a token at each preterminal and children elsewhere."""
    if len(tree) == 1 and isinstance(tree[0], str):
        return {"label": tree.label(), "token": tree[0]}
    return {"label": tree.label(), "children": [tree_to_dict(child) for child in tree]}


def generate_trees(n=10, seed=None):
    """Yield aligned English and Kalamang trees, loading both grammars once."""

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

    target_grammar = CFG.fromstring(get_words.GRAMMAR_PATH.read_text(encoding="utf-8"))

    for _ in range(n):
        english_tree = sample_cfg(grammar, rng)
        kalamang_tree = translate_tree(english_tree, nouns, verbs, rng, target_grammar)
        yield english_tree, kalamang_tree


def generate_sentences(n=10, seed=None):
    """Return surface sentence pairs for the existing CLI and dataset callers."""
    return [
        (realize_english(source), realize_kalamang(target))
        for source, target in generate_trees(n, seed)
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
