from nltk import CFG, Nonterminal
import argparse
import json
import random
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
GRAMMAR_PATH = HERE / "english_grammar.cfg"



WORDLIST_PATH = HERE.parents[2] / "data" / "resources" / "wordlist.json"
TRANSITIVE_VERBS = {
    "add", "adjust", "answer", "arrange", "ask", "bite", "block", "blow",
    "boil", "borrow", "braid", "break", "bring", "burn", "bury", "carry",
    "carve", "catch", "change", "chase", "check", "chop", "close", "collect",
    "comb", "connect", "consume", "cook", "count", "cut", "destroy", "divide",
    "drag", "drill", "drink", "drop", "dry", "eat", "expel", "face", "fan",
    "feel", "fight", "fill", "filter", "finish", "fold", "follow", "force",
    "forget", "grab", "grow", "hand", "hang", "heap", "hear", "help", "hide",
    "hit", "hold", "hug", "kindle", "know", "lead", "learn", "leave", "lick",
    "lift", "like", "load", "lock", "marry", "massage", "measure", "meet", "mix",
    "move", "nail", "open", "order", "paddle", "paint", "peel", "pestle", "plane",
    "plant", "play", "pluck", "pour", "prevent", "prick", "promise", "pull", "punch",
    "push", "put", "read", "receive", "record", "remember", "report", "rinse", "rock",
    "roll", "scratch", "see", "send", "show", "smell", "squeeze", "take", "teach",
    "tell", "touch", "use", "wash", "wear", "win", "write",
}

IRREGULAR_LEMMAS = {
    "am": "be", "are": "be", "is": "be", "was": "be", "were": "be",
    "does": "do", "goes": "go", "has": "have",
    "ate": "eat", "bit": "bite", "bought": "buy", "brought": "bring",
    "came": "come", "did": "do", "drank": "drink", "drove": "drive",
    "fell": "fall", "flew": "fly", "forgot": "forget", "gave": "give",
    "got": "get", "had": "have", "heard": "hear", "held": "hold",
    "kept": "keep", "knew": "know", "left": "leave", "lost": "lose",
    "made": "make", "meant": "mean", "met": "meet", "paid": "pay",
    "put": "put", "read": "read", "rode": "ride", "ran": "run",
    "said": "say", "saw": "see", "sent": "send", "sat": "sit",
    "slept": "sleep", "spoke": "speak", "spent": "spend", "stood": "stand",
    "swam": "swim", "taught": "teach", "told": "tell", "thought": "think",
    "took": "take", "understood": "understand", "wore": "wear", "won": "win",
    "wrote": "write",
}


def load_lexicons():
    """Build verified English-to-Kalamang noun and verb mappings from ke entries.
    
    Output:
        nouns = {}
    """
    with [WORDLIST_PATH].open(encoding="utf-8") as wordlist_file:
        data = json.load(wordlist_file)

    nouns = {}
    verbs = {}
    for kalamang, entry in data["ke"].items():
        if not entry or len(entry) < 2 or not isinstance(entry[1], str):
            continue
        part_of_speech, english = entry[0], entry[1].strip()
        if not english:
            continue
        if part_of_speech == "n":
            english = re.sub(r"^(?:a|an|the)\s+", "", english, flags=re.IGNORECASE)
            if is_usable_noun(english):
                nouns.setdefault(english, []).append(kalamang)
        elif part_of_speech == "v":
            lemma = normalize_verb(english)
            # Keep this minimal fragment to single-word verbs so inflection and
            # lexical lookup are unambiguous.
            if lemma in TRANSITIVE_VERBS:
                verbs.setdefault(lemma.casefold(), []).append(kalamang)
    known_lemmas = set(verbs)
    verbs = {
        lemma: equivalents
        for lemma, equivalents in verbs.items()
        if normalize_verb(inflect_third_person(lemma), known_lemmas) == lemma
    }
    return nouns, verbs


def is_usable_noun(english):
    """Exclude gloss lists, punctuation, and obvious plural head nouns."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z -]*", english):
        return False
    words = english.casefold().split()
    if words[0] in {"his", "her", "my", "your", "our", "their"}:
        return False
    head = words[-1]
    singular_s_exceptions = {"bus", "fish", "news", "species"}
    return not (
        head.endswith("s")
        and not head.endswith("ss")
        and head not in singular_s_exceptions
    )


def normalize_verb(form, known_lemmas=None):
    """Map regular third-person/past forms and common irregulars to a lemma."""
    word = form.strip().casefold()
    if word in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[word]
    if re.fullmatch(r"[a-z]+", word):
        if known_lemmas is not None and word.endswith("ies") and len(word) > 3:
            candidates = (word[:-3] + "y", word[:-3] + "ie")
            return next((c for c in candidates if known_lemmas and c in known_lemmas), candidates[0])
        if word.endswith("ied") and len(word) > 3:
            return word[:-3] + "y"
        if known_lemmas is not None and word.endswith(("ches", "shes", "xes", "zes", "sses", "oes")):
            candidates = (word[:-2], word[:-1])
            return next((c for c in candidates if known_lemmas and c in known_lemmas), candidates[0])
        if known_lemmas is not None and word.endswith("s") and len(word) > 1:
            candidate = word[:-1]
            return candidate if known_lemmas is None or candidate in known_lemmas else word
        if word.endswith("ed") and len(word) > 3:
            stem = word[:-2]
            if stem.endswith(stem[-1:] * 2) and len(stem) > 2:
                return stem[:-1]
            if stem.endswith(("c", "g", "v", "z")):
                return stem + "e"
            return stem
    return word


def inflect_third_person(lemma):
    """Return the regular third-person singular form for a generated subject."""
    if lemma.endswith("y") and len(lemma) > 1 and lemma[-2] not in "aeiou":
        return lemma[:-1] + "ies"
    if lemma.endswith("s"):
        return lemma[:-1] + "sses"
    if lemma.endswith(("x", "z", "ch", "sh", "o")):
        return lemma + "es"
    return lemma + "s"


def fix_article(det, noun):
    """Correct the indefinite article based on the noun."""

    if noun[0].isupper():
        return "the"

    if det in ("a", "an"):
        return "an" if noun[0].lower() in "aeiou" else "a"

    return det


def sample_cfg(grammar, rng, cfactor=0.25):
    """Generate a random sentence from a CFG, while discouraging recursive expansions.

    Parameters:
        grammar: a set of production rules loaded from a .cfg file
        rng: a random seed generator
        cfactor: the probability by which a weight is multiplied each time it's been selected. controls how tight the convergence is. 0 < cfactor < 1.0
    
    Example:
    >>> sample_cfg(grammar, rng)
    ??

    """

    counts = Counter()

    def expand(symbol):
        # Base case: terminal (a word or a clitic)
        if isinstance(symbol, str): 
            return [symbol]

        # Takes productions which have the chosen symbol on the lhs. In the case where there are multiple, it takes all of them. 
        rules = grammar.productions(lhs=symbol)

        # Reduce the weight of previously selected productions
        weights = [cfactor ** counts[rule] for rule in rules]

        # Randomly samples 10 production rules with replacement based on weights, takes first sampled rule
        rule = rng.choices(rules, weights=weights, k=10)[0]

        counts[rule] += 1 # Enter the production

        words = []
        # Recursively expand children
        for child in rule.rhs():
            words.extend(expand(child))

        # Backtracking - exit the production
        counts[rule] -= 1

        return words

    return expand(grammar.start())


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

    # Keep nouns and transitive verbs with Kalamang equivalents
    rules = []

    for rule in grammar.productions():
        category = rule.lhs().symbol()

        if category == "N" and rule.rhs()[0] not in nouns:
            continue

        if category == "V" and rule.rhs()[0] not in verbs:
            continue

        rules.append(rule)

    grammar = CFG(grammar.start(), rules)

    pairs = []

    for _ in range(n):
        # Generate English using the CFG
        # This seems a little too deterministic
        det1, subject, verb, det2, obj = sample_cfg(grammar, rng)

        # Look up Kalamang equivalents
        subject_ka = rng.choice(nouns[subject])
        object_ka = rng.choice(nouns[obj])
        verb_ka = rng.choice(verbs[verb])

        # Apply English morphology
        # Note to self: I guess this isn't handled by the CFG?
        det1 = fix_article(det1, subject)
        det2 = fix_article(det2, obj)
        verb_form = inflect_third_person(verb)

        english = f"{det1} {subject} {verb_form} {det2} {obj}"

        # Kalamang: SOV order, object marking, omit determiners
        kalamang = f"{subject_ka} {object_ka}=at {verb_ka}"

        pairs.append((english, kalamang))

    return pairs


    

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", nargs="?", type=int, default=10,
                        help="number of sentence pairs to generate (default: 10)")
    parser.add_argument("--seed", type=int, help="seed for repeatable output")
    args = parser.parse_args()

    for index, (english, kalamang) in enumerate(
        generate_sentences(args.n, seed=args.seed), start=1
    ):
        print(f"{index}. EN: {english}")
        print(f"   KA: {kalamang}")

if __name__ == "__main__":
    main()
