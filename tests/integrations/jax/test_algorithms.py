"""Each training algorithm of the ML library, on a tiny model, run in Lean and compared with JAX."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from values import floats, run
from verity_ml.layers import GQA, SwiGLU
from verity_ml.models import Transformer
from verity_ml.recipes import algorithms

MODEL = Transformer(4, 8, GQA(2, 1, 2), ((2, SwiGLU(4)),))
CASES = [("full", r) for r in ("muon", "lion", "adafactor", "shampoo", "sgd", "muon-ema")] + [
    (n, "adamw") for n in ("full", "lora", "qat", "last-layers", "grow")
]


def concrete(shapes, seed):
    rng = np.random.default_rng(seed)
    return jax.tree.map(lambda s: jnp.asarray(0.5 * rng.standard_normal(s.shape), s.dtype), shapes)


class Algorithms(unittest.TestCase):
    def test_against_jax(self):
        for name, rule in CASES:
            with self.subTest(name=name, rule=rule):
                fn, ((trained, state), frozen, _) = algorithms.recipe(MODEL, name, 1, 3, rule=rule, rate=0.01)
                p = MODEL.init(5)
                trained = concrete(trained, 1)
                tables = MODEL.positions(3)
                frozen = jax.tree.map(lambda x: x, frozen)
                if name in ("lora", "qat"):
                    frozen = (p, tables)
                elif name == "last-layers":
                    frozen = (concrete(frozen[0], 2), tables)
                else:
                    frozen = tables
                state = algorithms.clipped(rule, 0.01).init(trained) if rule != "adamw" else \
                    __import__("verity_ml.train", fromlist=["adamw"]).adamw(0.01).init(trained)
                rows = jnp.array([[[1, 2, 1, 0]]], jnp.int32)
                actual, expected = map(floats, run(fn, (trained, state), frozen, rows))
                np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
