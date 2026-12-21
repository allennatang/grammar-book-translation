"""Run from this directory with python -m unittest test_generate_sentences."""

import random
import unittest

from nltk import CFG, Tree

if __package__:
    from . import generate_sentences as gen
else:
    import generate_sentences as gen


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = CFG.fromstring(gen.GRAMMAR_PATH.read_text(encoding="utf-8"))
        cls.target_text = gen.get_words.GRAMMAR_PATH.read_text(encoding="utf-8")
        cls.target = CFG.fromstring(cls.target_text)

    def test_generated_derivations(self):
        source_rules = set(self.source.productions())
        target_rules = set(self.target.productions())
        categories = set()
        for source, target in gen.generate_trees(100, seed=65):
            self.assertTrue(set(source.productions()) <= source_rules)
            self.assertTrue(set(target.productions()) <= target_rules)
            categories.add(target[1][-1].label())
            original = source.copy(deep=True)
            gen.realize_english(source)
            self.assertEqual(source, original)
        self.assertEqual(categories, {"IT", "TR", "DV_at", "DV_loc"})

    def test_recipient_and_theme(self):
        for verb, translation, marker in [
            ("show", "naunak", "=at"),
            ("send", "kama", "=at"),
            ("send", "kiempanait", "=at"),
            ("sell", "parein", "=konggo"),
        ]:
            with self.subTest(translation=translation):
                target = self.transfer(verb, translation, self.target)
                self.assertEqual(gen.realize_kalamang(target),
                                 f"tumun buk=at guru{marker} {translation}")
                obj = gen.tree_to_dict(target)["children"][1]["children"][0]
                self.assertEqual(obj["children"][1], {"label": "CL_obj", "token": "=at"})

    def test_order_comes_from_target_grammar(self):
        alternate = self.target_text.replace("NP_obj NP_indirect DV_at",
                                             "NP_indirect NP_obj DV_at")
        target = self.transfer("show", "naunak", CFG.fromstring(alternate))
        self.assertEqual(gen.realize_kalamang(target), "tumun guru=at buk=at naunak")

    def transfer(self, verb, translation, grammar):
        source = Tree.fromstring(f"""
            (S (NP_subj (Det the) (N child))
               (VP (V_ditr {verb})
                   (NP_indirect (Det the) (N teacher))
                   (NP_obj (Det the) (N book))))""")
        nouns = {"child": ["tumun"], "teacher": ["guru"], "book": ["buk"]}
        verbs = {"V_ditr": {verb: [translation]}}
        return gen.translate_tree(source, nouns, verbs, random.Random(65), grammar)
