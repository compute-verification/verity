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

    def test_cooldown(self):
        from learning.train import cosine_multiplier as multiplier

        for step in range(1, 17):
            self.assertEqual(multiplier(step, 16, 0), 1)
            if step <= 12:
                self.assertEqual(multiplier(step, 16, 4), 1)
            else:
                self.assertEqual(multiplier(step, 16, 4), multiplier(step - 12, 4, 4))
        self.assertAlmostEqual(multiplier(15, 16, 4), 0.55)
        with self.assertRaises(ValueError):
            multiplier(1, 16, 17)

    def test_batch_preserves_prefix(self):
        data = torch.empty(1).expand(90_000_000)
        flat = [
            c.task.starts(data, 19, 1024 // b, b, 256, continuation=True).flatten()
            for b in (1, 8, 64)
        ]
        for offsets in flat:
            torch.testing.assert_close(offsets, flat[0])

    def test_prefix_control(self):
        from unittest.mock import patch

        tiny = torch.empty(1).expand(90_000_000)
        offsets = c.task.starts(tiny, 7, 4, 5, 32, continuation=True)
        with patch.object(c.task, "windows", side_effect=lambda _, i, __: i):
            matched = torch.stack(list(c.task.matched_prefix(tiny, 7, 4, 5, 32)))
        torch.testing.assert_close(matched, offsets - 18_000_000)
        self.assertTrue(
            (matched >= 54_000_000).all() and (matched + 32 < 72_000_000).all()
        )
        data = dict(
            phase="control",
            locked=[("full", 0.0001, 8, 2.1), ("spread", 0.003, 17, 2.2)],
            prefix_loss=[2.3, 2.4],
        )
        self.assertEqual(
            [(r["loss"], r["prefix_loss"]) for r in c.unpack(data)],
            [([2.1], [2.3]), ([2.2], [2.4])],
        )
        with self.assertRaises(ValueError):
            c.unpack(dict(data, prefix_loss=[2.3]))

    def test_terminal_search(self):
        import json
        from unittest.mock import patch

        trials = [("scale", 0.01, 16), ("scale", 0.003, 23)]
        rows = [
            dict(
                arm=arm,
                lr=lr,
                checkpoints=[n],
                loss=[2.0],
                trainable=1,
                seed=7,
                phase="search",
            )
            for arm, lr, n in trials
        ]
        args = (
            "search --device rocm --data unused --seed 7 "
            "--lock scale,0.01,16 --lock scale,0.003,23"
        ).split()
        with (
            patch.object(c, "setup"),
            patch.object(c.task, "data", return_value=(None, None)),
            patch.object(c, "run", return_value=rows) as run,
            patch.object(c.task, "emit") as emit,
        ):
            c.main(args)
            self.assertTrue(run.call_args.kwargs["terminal_only"])
            result = json.loads(json.dumps(emit.call_args.args[0]))
            decoded = c.unpack(result)
            self.assertEqual(
                [(r["arm"], r["lr"], r["checkpoints"][0]) for r in decoded], trials
            )
            self.assertTrue(all(r["phase"] == "search" for r in decoded))
            with self.assertRaises(ValueError):
                c.main(["confirm", *args[1:]])

    def test_build_and_training_share_the_same_settings(self):
        from learning.programs.updates import parse_lock, validate_trial

        valid = parse_lock("full,0.0003,16")
        self.assertEqual(valid, ("full", 0.0003, 16))
        validate_trial(*valid)
        for rate in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                validate_trial("full", rate, 16)
        for lock in (
            "missing,0.001,16",
            "spread-dense-first,0.001,1",
            "full,0.001,1025",
        ):
            with self.assertRaises(ValueError):
                validate_trial(*parse_lock(lock))

    def test_packed_curve(self):
        import json

        rows = [
            {
                "arm": arm,
                "lr": lr,
                "loss": [1.234567] * 32,
                "checkpoints": list(range(16, 513, 16)),
            }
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

        f = {"E": 0, "A": 10, "gamma": 1, "C_lo": 1, "C_hi": 100}
        rows = [
            {
                "phase": "search",
                "seed": i,
                "arm": "last",
                "lr": 0.001,
                "checkpoints": [16, 32],
                "bpb": [1.1],
                "loss": [0.9 if i % 2 else 1.1, 1.1 if i % 2 else 0.9],
            }
            for i in range(4)
        ]
        self.assertEqual(gain.select(rows, f), {})
        rows[1]["loss"][1] = 0.9
        self.assertEqual(gain.select(rows, f)["last"]["steps"], 32)

    def test_layout(self):
        from learning.conjectures.dots import cuts, layout, macs
        from learning.experiments.gain import compute

        ref = {"width": 256, "batch": 64, "depth": 6, "context": 256}
        f, b, m = map(macs, layout("full"))
        self.assertEqual(f + b, compute(ref, 1))
        self.assertEqual(b, 2 * f)
        self.assertEqual(m, 0)
        local, spread = [list(map(macs, layout(a))) for a in ("local", "spread")]
        self.assertEqual(local[0], spread[0])
        self.assertEqual(local[2], spread[2])
        self.assertLess(local[1], spread[1])
        self.assertEqual(cuts((2, 8, 5), 1, 12615, 1, 1), 2 * 8 * 5 * 12615)
        self.assertEqual(
            cuts((2, 8, 5), 2 * 8 * 12615, 12615, 1, 100), 2 * 32 * 8 * (3 + 3 + 2)
        )
