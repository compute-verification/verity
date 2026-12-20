"""Run the strict adapter and require bounded, random-access witness inspection."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from calibration.learning.learning import corpus
from calibration.learning.learning.experiments import byte_update


class ByteUpdate(unittest.TestCase):
    def test_strict_round_trip(self):
        text = torch.arange(256, dtype=torch.uint8).repeat(17)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = byte_update.run(text, text, root)
            self.assertEqual(
                result, json.loads((root / "evaluations.jsonl").read_text())
            )
            self.assertEqual(result["verified_words"], 3073)
            self.assertGreater(result["changed"], 0)
            self.assertLess(result["train_bpb"][1], result["train_bpb"][0])
            raw = corpus.read_bytes(root, "circuits", result["circuit"])
            from verity.circuits.layout import Circuit

            calls = set()
            gate = Circuit.gate

            def lookup(c, i):
                calls.add(i)
                return gate(c, i)

            with (
                patch.object(Circuit, "gate", lookup),
                patch.object(
                    Circuit, "gates", side_effect=AssertionError("enumeration")
                ),
                patch.object(
                    Circuit, "root_outputs", side_effect=AssertionError("outputs")
                ),
            ):
                restored = byte_update.inspect(raw, 255)
            # One readout dot, eight four-term gradient dots and two update ops per weight.
            self.assertEqual(
                calls, set(restored["witness"]["macs"] + restored["witness"]["block"])
            )
            self.assertEqual(
                restored["boolean"],
                result["update_boolean"] + result["readout_boolean"],
            )
            self.assertEqual(restored["ands"], result["ands"])
            w = restored["witness"]
            self.assertEqual(len(set(w["weights"])), 8)
            self.assertEqual(len(w["block"]), 48)
            self.assertEqual(len(w["incoming"]), 4)
            self.assertEqual(w["advice_bits"], 128)
            self.assertGreater(w["boolean"], 0)
