import tempfile
import unittest
from pathlib import Path

import torch

from calibration.learning.learning import corpus
from calibration.learning.learning.experiments.weight_sharing import build, program
from calibration.learning.learning.trace import trace


class Sharing(unittest.TestCase):
    def test_pair(self):
        shared, cloned = [build(8, 4, a, 7) for a in ("shared", "cloned")]
        self.assertEqual(len(shared.blocks), 1)
        self.assertIsNot(cloned.blocks[0], cloned.blocks[5])
        x = torch.arange(10).reshape(2, 5)
        torch.testing.assert_close(cloned(x), shared(x), rtol=0, atol=0)
        loss, step, state = program(shared)
        correction = torch.tensor([0.01, 20.0])
        updated, _ = step(state, x, correction)
        # Compare a full functional step to native AdamW on the same tied graph.
        opt = torch.optim.AdamW(shared.parameters(), lr=0.001, betas=(0.9, 0.95))
        shared(x).backward()
        torch.nn.utils.clip_grad_norm_(shared.parameters(), 1.0)
        opt.step()
        for k, p in shared.named_parameters():
            torch.testing.assert_close(updated[0][k], p, atol=1e-6, rtol=1e-5)

    def test_graph(self):
        _, step, state = program(build(8, 4, "alternating", 8))
        graph = trace(
            step, state, torch.arange(10).reshape(2, 5), torch.tensor([0.01, 20.0])
        )
        with tempfile.TemporaryDirectory() as d:
            key = corpus.store(d, "traces", graph)
            self.assertEqual(corpus.read(d, "traces", key), graph)
            self.assertEqual(corpus.store(d, "traces", graph), key)
            self.assertEqual(len(list(Path(d).rglob("*.gz"))), 1)
