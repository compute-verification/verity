import unittest

from learning.experiments import reference as ref
from learning.experiments.frontier import CHECK, RECIPES, VERSION, schedule


def sample(i, s):
    w, d, opt, lr, policy = RECIPES[i]
    return {
        "task": VERSION,
        "seed": s,
        "recipe": i,
        "width": w,
        "depth": d,
        "context": 256,
        "batch": 64,
        "optimizer": opt,
        "lr": lr,
        "schedule": policy,
        "profile": schedule(i),
        "scores": [
            [1 + (1 + p + i) / u**0.3 for p in range(2)] for u, _ in schedule(i)
        ],
    }


class Frontier(unittest.TestCase):
    def test_long_schedule_is_separate(self):
        for i in range(len(RECIPES)):
            old = schedule(i)
            new = schedule(i, extended=True)
            self.assertEqual(new[: len(old)], old)
            self.assertEqual(new[-1][0], 4 * old[-1][0])
            self.assertEqual(len(set(b for b, _ in new)), len(new))
        with self.assertRaises(ValueError):
            ref.validate([dict(sample(0, 1), task=VERSION + "-long")])

    def test_separate_horizons(self):
        import numpy as np
        from learning.experiments.frontier import sweep

        train = np.zeros(72_000_000, np.uint8)
        valid = np.arange(256, dtype=np.uint8)

        def run(horizons=None):
            return sweep(5, 42, train, valid, True, horizons=horizons)

        joint = run([3, 1])
        self.assertEqual(joint["profile"], [(1, 1), (3, 3)])
        self.assertEqual(joint["scores"], [run([i])["scores"][0] for i in [1, 3]])
        self.assertEqual(joint["scores"][-1], run()["scores"][-1])
        with self.assertRaises(ValueError):
            run([2, 2])
        with self.assertRaises(ValueError):
            run([5])

    def test_heldout(self):
        rows = [sample(i, 12101) for i in range(8)]
        rank = ref.rank(rows)
        for r in rows:
            for (u, n), pair in zip(r["profile"], r["scores"]):
                if u in CHECK:
                    pair[0] = 100
        self.assertEqual(rank, ref.rank(rows))
        self.assertTrue(all(p[1] < 10 for p in ref.envelope(rows, 0)))
        with self.assertRaises(ValueError):
            ref.validate(rows + rows)

    def test_support(self):
        curve = ref.Curve(ref.envelope([sample(0, 1)], 0))
        self.assertIsNone(curve.cost(0))
        self.assertIsNone(curve.gain(2, 0))
        a, b = curve.y[4:6]
        self.assertAlmostEqual(curve.loss(curve.cost(a)), a)
        self.assertAlmostEqual(curve.gain(a, b) * curve.gain(b, a), 1.0)
        self.assertEqual(
            ref.assess([curve], [(a, b)] * 8, 1000, 7)["decision"], "unresolved"
        )
        self.assertEqual(ref.assess([curve], [(a, b)] * 8, 1.1, 7)["decision"], "pass")

    def test_one_decisive_miss_is_enough(self):
        from unittest.mock import Mock

        curve = Mock()
        pairs = [(2, 1.5)] * 8
        curve.thresholds.return_value = (1.4, 1.6)
        result = ref.assess([curve], pairs, 1.1, 7)
        self.assertEqual((result["low"], result["high"]), (0, 8))
        self.assertEqual(result["decision"], "miss")

        curve.thresholds.side_effect = [None, None] + [(1.6, 1.6)] * 6
        self.assertEqual(ref.assess([curve], pairs, 1.1, 7)["decision"], "unresolved")
        curve.thresholds.side_effect = [None] + [(1.6, 1.6)] * 7
        self.assertEqual(ref.assess([curve], pairs, 1.1, 7)["decision"], "pass")

    def test_scores_keep_update_batches_distinct(self):
        rows = [sample(i, s) for i in (0, 1) for s in range(4)]
        obs = [
            dict(
                phase="confirm",
                task=VERSION,
                device="rocm",
                width=256,
                depth=6,
                context=256,
                batch=64,
                update_batch=b,
                arm="full",
                lr=0.0003,
                checkpoints=[16],
                loss=[1.2 if b == 8 else 1.8],
                bpb=[1.5],
                seed=s,
            )
            for b in (8, 64)
            for s in range(8)
        ]
        obs += [
            dict(r, cooldown=128, loss=[1.8]) for r in obs if r["update_batch"] == 8
        ]
        with self.assertRaisesRegex(ValueError, "wrong continuation task"):
            ref.analyze(rows, [dict(obs[0], task="enwik8-v1")])
        r = ref.analyze(rows, obs)
        self.assertEqual(
            {
                (x["update_batch"], x["cooldown"]): x["decision"]
                for x in r["results"]
                if x["gain"] == 1.1
            },
            {(8, 0): "pass", (64, 0): "miss", (8, 128): "miss"},
        )

    def test_paired(self):
        rows = [sample(i, s) for i in [0, 1] for s in range(4)]
        self.assertEqual(len(ref.analyze(rows, [])["panels"]), 2)
        with self.assertRaises(ValueError):
            ref.analyze(rows[:-1], [])
