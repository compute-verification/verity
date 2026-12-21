import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from learning import build
from learning.conjectures import comparison as cost
from learning.witnesses.projections import ADVICE


class Comparison(unittest.TestCase):
    def test_strict_and_unmatched(self):
        ref = (100, {"norm": 4})
        # The unpriced work could be arbitrarily expensive.
        self.assertIsNone(cost.compare((1, {"extra": 1}), ref)["ratio_upper"])
        self.assertFalse(cost.compare((1, {"norm": 6}), ref)["below_trial"])
        self.assertTrue(cost.compare((124, {"norm": 5}), ref)["below_trial"])
        self.assertFalse(cost.compare((125, {"norm": 1}), ref)["below_trial"])
        self.assertEqual(cost.compare((70, {"norm": 3}), ref)["ratio_upper"], "3/4")

    def test_lora(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            root = Path(d)

            def compile_cost(arm, n, rate):
                row = build.prepare(root, arm, n, rate, ADVICE)
                return cost.cost(root, json.loads(json.dumps(row)))

            ref = compile_cost("full", 16, 0.0003)
            candidate = compile_cost("lora-6x8", 17, 0.003)
            bound = cost.compare(candidate, ref)
            self.assertEqual(bound["unmatched"], 0)
            self.assertEqual(bound["ratio_upper"], "17/16")
            self.assertTrue(bound["below_trial"])
            self.assertLess(candidate[0], ref[0])
            with self.assertRaises(ValueError):
                cost.cost(root, dict(arm="norm", steps=16))
