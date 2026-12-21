"""Exhaust the small integer optimization and exercise the documented circuit."""

import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from learning import build
from learning.conjectures import joint


class Joint(unittest.TestCase):
    def test_touched_matches_exhaustive_search(self):
        for t, e, r, b, beta in product(
            (1, 3, 5),
            (0, 2, 8),
            (1, 3, 5),
            (0, 7, 8, 32),
            (Fraction(1), Fraction(1, 2), Fraction(1, 3)),
        ):
            best = max(
                t * w + r * a
                for w in range(e + 1)
                for a in range(1 + b // (16 * beta))
                if 16 * beta * (w + a) <= b
            )
            self.assertEqual(joint.touched(t, e, r, b, beta), best)

    def test_rank_six_replay(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = build.prepare(root, "lora-4x6", 17, 0.003, 0)
            bound = joint.analyze(root, row)
            self.assertEqual(bound["advice_bits"], 16 * 98304)
            self.assertEqual(bound["trial_floor"], 158208556321997)
            self.assertEqual(
                bound["conditional_gate_cap"], 17 * 4 * (4096 + 1030) * 98304 * 12615
            )
            self.assertLess(
                bound["conditional_gate_cap"] * 100, 3 * bound["reference_gates"]
            )
            self.assertGreater(bound["conditional_gate_cap"], bound["trial_floor"])
            self.assertGreater(bound["remaining_gates"], 0)
            self.assertIsNone(
                joint.analyze(root, row, budget=bound["dot_gates"] - 1)[
                    "conditional_gate_cap"
                ]
            )
            with self.assertRaises(ValueError):
                joint.analyze(root, row, sequences=3)
            with self.assertRaises(ValueError):
                joint.analyze(root, dict(row, arm="full"))

    def test_channel_state(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            for arm, width in (("scale-norm", 32), ("scale-norm-4bit", 4)):
                root = Path(tmp)
                row = build.prepare(root, arm, 27, 0.01, 0)
                bound = joint.analyze(root, row)
                self.assertEqual(bound["advice_bits"], 14336 * width)
                self.assertLess(bound["conditional_gate_cap"], bound["trial_floor"])
                self.assertGreater(bound["remaining_gates"], 0)
