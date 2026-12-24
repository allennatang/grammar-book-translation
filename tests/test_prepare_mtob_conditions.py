import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_mtob_conditions import main, split_mixed_pairs


class ConditionsTest(unittest.TestCase):
    def test_original_validation_and_disjoint_training(self):
        rows = [(str(i), f"human-{i}") for i in range(175)]
        indices = list(range(len(rows)))
        random.Random(65).shuffle(indices)
        held_out = set(indices[:18])
        expected = [pair for i, pair in enumerate(rows) if i in held_out]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            human = root / "human.json"
            qwen = root / "qwen.json"
            human.write_text(json.dumps([dict(source=s, target=t) for s, t in rows]))
            qwen.write_text(json.dumps([dict(source=s, target=f"qwen-{s}") for s, _ in reversed(rows)]))
            args = ["prepare", "--human-mtob-file", str(human), "--translated-mtob-file",
                    str(qwen), "--output-dir", tmp]
            with patch.object(sys, "argv", args), patch("builtins.print"):
                main()

            def read(name):
                records = json.loads((root / f"{name}_seed65.json").read_text())
                return [(r["original"], r["translation"]) for r in records]

            self.assertEqual(read("human_mtob_validation"), expected)
            mixed = read("human_mtob_half_translated_mtob_half")
            self.assertEqual(len(mixed), 157)
            self.assertEqual({s for s, _ in mixed}, {str(i) for i in indices[18:]})
            self.assertEqual(sum(t == f"human-{s}" for s, t in mixed), 79)
            self.assertEqual(sum(t == f"qwen-{s}" for s, t in mixed), 78)

    def test_missing_and_repeated_sources(self):
        human = [("a", "A"), ("a", "other"), ("b", "B"), ("c", "C"), ("d", "D")]
        qwen = [("b", "qb"), ("b", "other"), ("extra", "extra")]
        self.assertEqual(split_mixed_pairs(human, qwen, 65),
                         ([("a", "A"), ("c", "C"), ("d", "D")], [("b", "qb")]))
