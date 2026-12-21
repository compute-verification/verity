"""Replay low-rank corrections using only packed offsets and fixed initialization."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
            result = run_program(model, arm, [data] * 8, 0.01, 8, [8], lambda m: m)[0]
            torch.testing.assert_close(result(data), model(data))
            self.assertFalse(torch.equal(result(data), start(data)))
            payload = state.encode(model)
            self.assertEqual(payload.numel() * 8, 16 * 6 * 16 * 2 * bits)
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
            self.assertEqual(
                bound["conditional_gate_cap"], 256 * 4 * 6144 * 1025 * 12615
            )

    def test_replay_on_the_final_training_batch(self):
        from learning.witnesses.replay import check_last_batch

        start = Decoder(16, 6, 8)
        batches = [torch.randint(256, (4, 9)) for _ in range(7)]
        for arm in (
            "readout-4bit",
            "scale-norm-4bit",
            "lora-6x1-2bit",
            "lora-6x8-4bit",
        ):

            def initialize(arm=arm):
                torch.manual_seed(123)
                return adapt(start, arm)

            model, fresh = initialize(), initialize()
            reports = []
            stream = check_last_batch(
                batches, len(batches), model, fresh, arm, 2, reports
            )
            unchanged = run_program(
                initialize(),
                arm,
                batches,
                0.003,
                7,
                [7],
                lambda m: m(batches[0]).item(),
            )
            checked = run_program(
                model, arm, stream, 0.003, 7, [7], lambda m: m(batches[0]).item()
            )
            self.assertEqual(unchanged, checked)
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["mismatch_bytes"], 0)
            self.assertEqual(reports[0]["full_mismatch_bytes"], 0)
            self.assertIsNone(reports[0]["first"])
            self.assertGreater(reports[0]["bits"], 0)

    def test_replay_detects_incorrect_initialization(self):
        from learning.witnesses.replay import compare

        start = Decoder(16, 6, 8)
        arm = "lora-6x2-4bit"
        model = adapt(start, arm)
        other = adapt(start, arm)
        out = compare(model, other, arm, torch.randint(256, (4, 9)), 2)
        self.assertGreater(out["mismatch_bytes"], 0)
        self.assertGreater(out["full_mismatch_bytes"], 0)
        self.assertEqual(divmod(out["first"], 3), (1, 1))
