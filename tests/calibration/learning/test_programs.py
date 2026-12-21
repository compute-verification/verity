import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from learning import build, corpus
from learning.experiments.curves import records
from learning.matrices import macs, products
from learning.population import priced
from learning.programs.decoder import Decoder
from learning.programs.functional import adapt, materialize, merge
from learning.programs.updates import PROGRAMS
from learning.train import train
from learning.witnesses import blocks
from learning.witnesses.projections import (
    ADVICE,
    check,
    encode,
    locate,
    schedule,
    witness,
)
from learning.witnesses.replay import compare


class Programs(unittest.TestCase):
    def test_initial_and_readout(self):
        model = Decoder(8, 2, 4)
        start = model.init(91)
        for arm in PROGRAMS:
            with self.subTest(arm=arm):
                p, f = adapt(start, arm, 1)
                self.assertTrue(p)
                merged = merge(materialize(p, f, arm))
                self.assertEqual(merged.keys(), start.keys())
                for k in start:
                    np.testing.assert_array_equal(merged[k], start[k])
        p, f = adapt(start, "readout", 1)
        p["vocab"] += 1.0
        np.testing.assert_array_equal(
            materialize(p, f, "readout")["vocab"], start["vocab"]
        )
        self.assertFalse(
            np.array_equal(
                materialize(p, f, "readout", terminal=True)["vocab"], start["vocab"]
            )
        )

    def test_literal_decoder_on_real_reads(self):
        model = Decoder(8, 1, 4)
        start = model.init(2)
        x = jnp.arange(8).reshape(2, 4)
        for arm in ("full", "spread", "scale", "readout"):
            plan = schedule(arm, 2, 8, 1)
            p, f = adapt(start, arm, 4)
            rows = []
            for step in range(2):
                reads = []
                model(materialize(p, f, arm), x, observe=reads.append)
                rows.append(
                    {
                        k: w.T.astype(jnp.bfloat16)
                        for k, (_, w, _) in zip(plan["matrices"], reads, strict=True)
                    }
                )
                p = jax.tree.map(lambda w: w + 0.02, p)
            initial = {
                k: (start[k] if k == "vocab" else start[k].T).astype(jnp.bfloat16)
                for k in plan["matrices"]
                if k in start
            }
            payload = encode(plan, ADVICE, rows)
            check(plan, ADVICE, initial, rows, payload)
            if payload.size:
                with self.assertRaises(ValueError):
                    check(plan, ADVICE, initial, rows, payload.at[0].add(1))

    def test_coded_replay(self):
        model = Decoder(8, 1, 4)
        x = jnp.arange(10).reshape(2, 5)
        for arm in (
            "readout-4bit",
            "scale-norm-4bit",
            "lora-6x2-2bit",
            "lora-6x1-4bit",
        ):
            p, f = adapt(model.init(2), arm, 4)
            p = jax.tree.map(
                lambda w: jnp.linspace(-0.1, 0.1, w.size).reshape(w.shape), p
            )
            r = compare(model, p, f, arm, x, 1)
            self.assertGreater(r["bits"], 0)
            self.assertEqual(r["full_mismatch_bytes"], 0)
            self.assertEqual(r["mismatch_bytes"], 0)

    def test_training_controls(self):
        model = Decoder(4, 1, 2)
        start = model.init(3)
        batches = np.arange(9, dtype=np.int32).reshape(3, 1, 3)
        for arm in (
            "local-dense-last",
            "spread-dense-first",
            "accumulate",
            "readout-4bit",
            "ternary",
            "scale",
            "sgd",
            "radam",
        ):
            weights, scores = train(
                model,
                start,
                batches,
                0.003,
                [3],
                lambda w: float(jnp.linalg.norm(w["blocks.0.down"])),
                arm=arm,
            )
            self.assertTrue(np.isfinite(scores).all())
            self.assertEqual(weights.keys(), start.keys())
            self.assertTrue(
                any(not np.array_equal(start[k], weights[k]) for k in weights), arm
            )

    def test_versions(self):
        first, last = [witness("spread-dense-" + s, 17) for s in ("first", "last")]
        self.assertEqual(first["macs"], last["macs"])
        self.assertGreater(first["uncovered_macs"], last["uncovered_macs"])
        for arm in ("norm", "accumulate", "shift"):
            self.assertEqual(witness(arm, 12, 0)["uncovered_macs"], 0)
        plan = schedule("fixed-6x4", 4)
        name = "blocks.0.qkv.a"
        self.assertEqual(
            locate(plan, 2**30, name, 0, 0, 0), locate(plan, 2**30, name, 3, 0, 0)
        )
        self.assertEqual(locate(plan, 0, name, 3, 0, 0), ("uncovered", None))

    def test_dense_once(self):
        row = dict(
            phase="search",
            task="enwik8-jax-v2",
            device="rocm",
            experiment="continuation",
            seed=3,
            width=256,
            depth=6,
            batch=64,
            context=256,
            steps=[2048],
            arm="local-dense-last",
            lr=0.003,
            checkpoints=[17],
            loss=[1.5],
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for item in records(root, row):
                corpus.append(root, item)
            [(item, cost)] = list(priced(root, lambda shape: macs({shape: 1})))
            self.assertEqual(
                cost, 2048 * macs(products("full")[0]) + witness(row["arm"], 17)["macs"]
            )

    def test_reference_input(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            row = build.prepare(root, "local-dense-last", 3, 0.003, ADVICE)
            row = json.loads(json.dumps(row))
            self.assertEqual([p["batches"] for p in row["phases"]], [2, 1])
            ref = build.inspect(root, row, "blocks.5.qkv", 2, 1, 0, 7)
            self.assertEqual(ref["source"], ("initial", 7))
            self.assertGreater(row["reference_dot_gates"], row["macs"])

            def price(key, depth):
                return blocks.chain(corpus.read_bytes(root, "circuits", key), depth)

            result = blocks.analyze(root, row, 536_700_000_000_000, 65_536, price)
            self.assertLess(result["blocks"], result["all_paid_blocks"])
            self.assertEqual(
                result["initial_macs"], 3 * witness("full", 1)["projection_macs"]
            )
            self.assertEqual(
                sum(p["copies"] * p["blocks"] for p in result["profiles"]),
                result["blocks"],
            )
            with self.assertRaises(ValueError):
                price(ref["circuit"], 255)
