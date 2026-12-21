import unittest

from learning.witnesses.projections import ADVICE, BATCH, CONTEXT, profile, witness

TOKENS = BATCH * CONTEXT


class Coverage(unittest.TestCase):
    def test_initial_projection_and_one_advice_word(self):
        self.assertEqual(witness("full", 1, 0)["uncovered_macs"], 0)
        w = witness("last", 2, 15)
        self.assertEqual(w["uncovered_macs"], 12 * 256**2 * TOKENS)
        self.assertEqual(w["advice_bits"], 0)
        self.assertEqual(
            w["uncovered_macs"] - witness("last", 2, 16)["uncovered_macs"], TOKENS
        )

    def test_initial_weights_are_free(self):
        # Per token position, 17 batches × 6 layers × 16d × rank 8 versus 73d².
        candidate = witness("lora-6x8", 17, 0)
        self.assertEqual(candidate["advice_bits"], 0)
        self.assertEqual(candidate["uncovered_macs"], 51 * 256**2 * TOKENS)
        self.assertEqual(
            witness("full", 16, 0)["uncovered_macs"], 15 * 73 * 256**2 * TOKENS
        )

    def test_continuation_batch(self):
        for arm in ("full", "spread", "spread-dense-last"):
            big, small = (witness(arm, 19, batch=n) for n in (64, 8))
            self.assertEqual(big["advice_bits"], small["advice_bits"])
            for field in ("uncovered_macs", "projection_macs"):
                self.assertEqual(big[field], 8 * small[field])
        merge = profile("spread")[4]
        self.assertEqual(
            witness("spread", 16)["macs"] - merge,
            8 * (witness("spread", 16, batch=8)["macs"] - merge),
        )
        with self.assertRaises(ValueError):
            witness("spread", 16, batch=0)

    def test_adapter_cost_includes_merge_once(self):
        for arm in ("local", "spread"):
            total, trained, extra, update, merge = profile(arm)
            self.assertEqual(trained, extra)
            self.assertEqual(extra, 24 * 16 * 256)
            self.assertGreater(merge, 0)
            w = witness(arm, 16)
            self.assertEqual(w["macs"], 16 * update + merge)
            self.assertEqual(w["projection_macs"], 16 * total * TOKENS)
            self.assertEqual(w["uncovered_macs"], (16 * extra - ADVICE // 16) * TOKENS)
