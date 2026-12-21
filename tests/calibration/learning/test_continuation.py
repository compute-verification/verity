import unittest

import torch
from learning.experiments import continuation as c


class Continuation(unittest.TestCase):
    def test_budget_and_merge(self):
        torch.set_num_threads(1)
        start = c.Decoder(32, 6, 32)
        x = torch.randint(256, (4, 33))
        counts = []
        for arm in c.ARMS:
            model = c.adapt(start, arm)
            torch.testing.assert_close(model(x), start(x))
            counts.append(sum(p.numel() for p in model.parameters() if p.requires_grad))
            c.train(model, [x], 0.001, [1], lambda m: m(x).item())
            merged = c.predictor(model)
            torch.testing.assert_close(model(x), merged(x))
            self.assertEqual(merged.state_dict().keys(), start.state_dict().keys())
        self.assertEqual(counts[-2:], [12288, 12288])
        self.assertGreater(counts[0], counts[1])

    def test_packed_curve(self):
        import json

        rows = [
            dict(
                arm=arm,
                lr=lr,
                loss=[1.234567] * 32,
                checkpoints=list(range(16, 513, 16)),
            )
            for arm in c.ARMS
            for lr in c.RATES
        ]
        result = c.pack(rows)
        self.assertLess(len(json.dumps(result, separators=(",", ":"))), 2250)
        for orig, new in zip(rows, c.unpack(result), strict=True):
            for field in orig:
                self.assertEqual(orig[field], new[field])

    def test_select_one_prefix(self):
        from learning.experiments import gain

        f = dict(E=0, A=10, gamma=1, C_lo=1, C_hi=100)
        rows = [
            dict(
                phase="search",
                seed=i,
                arm="last",
                lr=0.001,
                checkpoints=[16, 32],
                bpb=[1.1],
                loss=[0.9 if i % 2 else 1.1, 1.1 if i % 2 else 0.9],
            )
            for i in range(4)
        ]
        self.assertEqual(gain.select(rows, f), {})
        rows[1]["loss"][1] = 0.9
        self.assertEqual(gain.select(rows, f)["last"]["steps"], 32)
