"""Replay low-rank corrections using only packed offsets and fixed initialization."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from learning import build
from learning.conjectures import joint
from learning.programs.transformer import Decoder
from learning.programs.updates import adapt, run_program
from learning.witnesses import state


class FactorCode(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(411)

    def test_program_round_trip(self):
        start = Decoder(16, 6, 8)
        data = torch.randint(256, (4, 9))
        for bits in (2, 4):
            arm = f"lora-6x2-{bits}bit"
            torch.manual_seed(15)
            model = adapt(start, arm)
            torch.testing.assert_close(model(data), start(data))
            result = run_program(model, arm, [data]*8, 0.01, 8, [8], lambda m: m)[0]
            torch.testing.assert_close(result(data), model(data))
            self.assertFalse(torch.equal(result(data), start(data)))
            payload = state.encode(model)
            self.assertEqual(payload.numel()*8, 16*6*16*2*bits)
            torch.manual_seed(15)
            loaded = state.restore(adapt(start, arm), payload)
            self.assertTrue(torch.equal(payload, state.encode(loaded)))
            self.assertTrue(torch.equal(model(data), loaded(data)))
            with self.assertRaises(ValueError):
                state.restore(loaded, payload[1:])

    def test_singleton_exclusion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = build.prepare(root, "lora-6x1-2bit", 256, 0.001, 0)
            bound = joint.analyze(root, row)
            self.assertEqual(bound["advice_bits"], 49152)
            self.assertEqual(bound["conditional_gate_cap"], 256*4*6144*1025*12615)
