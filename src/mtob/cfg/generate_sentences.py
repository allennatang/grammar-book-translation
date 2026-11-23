from pathlib import Path
import nltk

from nltk import CFG, ChartParser
from nltk.parse.generate import generate
from nltk.grammar import FeatureGrammar
from nltk.parse import (
    FeatureChartParser,
    FeatureEarleyChartParser,
    RecursiveDescentParser,  # Fixed import location
)

grammar_path = Path(__file__).resolve().with_name("mygrammar.cfg")
grammar1 = nltk.CFG.fromstring(grammar_path.read_text(encoding="utf-8"))

### With prepositional phrase
# grammar1 = nltk.CFG.fromstring("""
#   S -> NP VP
#   VP -> V NP | V NP PP
#   PP -> P NP
#   V -> "saw" | "ate" | "walked"
#   NP -> "John" | "Mary" | "Bob" | Det N | Det N PP
#   Det -> "a" | "an" | "the" | "my"
#   N -> "man" | "dog" | "cat" | "telescope" | "park"
#   P -> "in" | "on" | "by" | "with"
#   """)

sentences = list(generate(grammar1))

print(f"Generated {len(sentences)} sentences")
#print(sentences)
parser = ChartParser(grammar1)

for sentence in sentences[:5]:
    trees = list(parser.parse(sentence))
    print(trees[0])

# sent = "Mary saw Bob".split()
# rd_parser = RecursiveDescentParser(grammar1)
# for tree in rd_parser.parse(sent):
#     print(tree)


