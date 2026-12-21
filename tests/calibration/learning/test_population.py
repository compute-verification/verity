import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from learning import corpus
from learning.experiments.gain import compute
from learning.matrices import capture, layout, macs
from learning.population import collect, curve, envelope, priced
from learning.train import train
from learning.witnesses.dots import cuts


class Population(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        self.file = Path(tmp.name) / "inputs.jsonl"
        self.row = dict(
            experiment="continuation",
            phase="confirm",
            seed=42,
            device="cpu",
            width=32,
            depth=6,
            batch=4,
            context=32,
            steps=[256],
            arm="local",
            lr=0.001,
            checkpoints=[1, 3],
            loss=[4.5, 4.4],
        )

    def test_reprice_without_model(self):
        self.file.write_text(
            json.dumps(self.row) + "\n" + json.dumps(dict(error="failed"))
        )
        self.assertEqual(
            collect(self.root, [self.file]), dict(observations=2, failures=1)
        )
        f, b, merge = layout("local", 32, 6, 4, 32)
        self.assertGreater(macs(merge), 0)
        saved = list(priced(self.root, math.prod))
        self.assertEqual(
            [c for _, c in saved],
            [compute(self.row, 256) + macs(merge) + n * macs(f + b) for n in (1, 3)],
        )
        first = saved[0][0]
        self.assertEqual(corpus.read(self.root, "sources", first["source"]), self.row)
        bounds = list(priced(self.root, lambda shape: cuts(shape, 1000000, 100, 1, 1)))
        self.assertEqual([r for r, _ in bounds], [r for r, _ in saved])
        self.assertTrue(
            all(0 < cap < c * 100 for (_, cap), (_, c) in zip(bounds, saved))
        )
        with self.assertRaises(FileExistsError):
            collect(self.root, [self.file])

    def test_confirmation_is_never_extended_by_exploration(self):
        extra = dict(self.row, seed=43, phase="resolution")
        self.file.write_text(json.dumps(self.row) + "\n" + json.dumps(extra))
        collect(self.root, [self.file])
        points = list(envelope(priced(self.root, math.prod)))
        self.assertEqual(
            {(p["cohort"], p["seeds"]) for p in points},
            {("confirm", (42,)), ("resolution", (43,))},
        )

    def test_no_partial_import(self):
        for bad in [
            self.row,
            dict(self.row, loss=[1]),
            dict(self.row, steps=[1]),
            dict(self.row, loss=[1, float("nan")]),
        ]:
            self.file.write_text(json.dumps(self.row) + "\n" + json.dumps(bad))
            with self.assertRaises(ValueError):
                collect(self.root, [self.file])
            self.assertFalse(self.root.exists())

    def test_panel_and_seed_separation(self):
        def sample(program, seed, y, panel="search", profile="cpu"):
            return dict(
                profile=profile, panel=panel, program=program, seed=seed, bpb=y, steps=1
            ), 10

        points = list(
            envelope(
                [
                    sample("a", 1, 3),
                    sample("a", 2, 4),
                    sample("b", 1, 2),
                    sample("b", 2, 6),
                    sample("c", 1, 1),
                    sample("d", 1, 1, "confirm"),
                    sample("e", 1, 1, profile="rocm"),
                ]
            )
        )
        self.assertEqual({p["program"] for p in points}, set("acde"))
        a = next(p for p in points if p["program"] == "a")
        self.assertEqual(a["bpb"], 3.5)
        self.assertAlmostEqual(a["seed_sd"], math.sqrt(0.5))

    def test_unregistered_program(self):
        class Predictor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(3, 2))

            def forward(self, x):
                return (x @ self.w).square().mean()

        x = torch.ones(4, 3)
        f, b, merge = capture(Predictor(), x)
        self.assertEqual(macs(f + b), 48)
        scores = train(Predictor(), [x, x], 0.01, [1, 2], lambda m: m(x).item())
        self.assertLess(scores[1], scores[0])
        for row in curve(
            self.root,
            profile="toy",
            program="custom",
            seed=1,
            fixed=merge,
            update=f + b,
            observations=[("dev", i, y) for i, y in enumerate(scores, 1)],
        ):
            corpus.append(self.root, row)
        self.assertEqual(
            [p["macs"] for p in envelope(priced(self.root, math.prod))], [48, 96]
        )
