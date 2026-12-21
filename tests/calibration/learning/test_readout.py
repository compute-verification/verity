"""Learning from dense gradients without using any updated matrix in training."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from learning import build
from learning.conjectures import joint
from learning.programs.transformer import Decoder
from learning.programs.updates import adapt, run_program


class Readout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(30)
        torch.set_num_threads(1)

    def test_forward_never_reads_the_returned_matrices(self):
        for arm in ("readout", "readout-4bit"):
            start = Decoder(8, 6, 5)
            model = adapt(start, arm)
            dense = [p for p in model.parameters() if p.ndim == 2]
            before = [p.detach().clone() for p in dense]
            x = torch.randint(256, (2, 6))
            observed = []

            def check(module, args, result):
                for old, current in zip(before, dense, strict=True):
                    self.assertTrue(torch.equal(old, current))
                observed.append(result.item())

            h = model.register_forward_hook(check)
            returned = run_program(model, arm, [x] * 6, 0.0001, 6, [6], lambda m: m)[0]
            h.remove()
            self.assertEqual(len(observed), 6)
            self.assertEqual(len(set(observed)) == 1, arm == "readout")
            self.assertFalse(torch.equal(returned.vocab.weight, start.vocab.weight))
            self.assertEqual(returned.state_dict().keys(), start.state_dict().keys())
            with self.assertRaises(ValueError):
                run_program(model, arm, [x] * 2, 0.01, 2, [1, 2], lambda _: None)

    def test_forward_advice_excludes_private_copies(self):
        for arm, bits in (("readout", 0), ("readout-4bit", 57344)):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                row = build.prepare(root, arm, 128, 0.0001, 0)
                self.assertEqual(row["uncovered_macs"], 0)
                bound = joint.analyze(root, row)
                self.assertEqual(bound["advice_bits"], bits)
                self.assertLess(bound["conditional_gate_cap"], bound["trial_floor"])
