"""A reused dot counts each execution. Shared tensor dependencies count once per cone."""

import unittest

import jax
import jax.numpy as jnp
from learning.survey import costs, topology
from verity_jax import analyze, derive, trace


class Survey(unittest.TestCase):
    def test_repeated(self):
        def f(w, x):
            def step(w, x):
                y = x @ w
                return w + y, y

            return jax.lax.scan(step, w, x)

        def profile(n):
            g = trace(f, jnp.ones((2, 2)), jax.ShapeDtypeStruct((n, 2, 2), jnp.float32))
            p = derive(g)
            with self.assertRaises(ValueError):
                costs(p, 0)
            return costs(p, 8 * n)

        one, many = profile(1), profile(10_000)
        self.assertEqual(set(one["glue_by_primitive"]), {"F32Add_v1"})
        for k in ("mac_gates", "glue_gates", "gates"):
            self.assertGreater(one[k], 0)
            self.assertEqual(many[k], 10_000 * one[k])
        self.assertEqual(one["gates"], one["mac_gates"] + one["glue_gates"])

    def test_shared(self):
        def f(x):
            y = x + x
            return y @ y, y @ x

        row = topology(analyze(trace(f, jnp.ones((3, 3)))))
        self.assertEqual(row["max_matrix_consumers"], 2)
        self.assertEqual(row["largest_glue_cone"], 1)
