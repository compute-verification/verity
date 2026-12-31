"""A program file read back gives the definitions written, and the same analysis."""

import tempfile
import unittest

import jax.numpy as jnp
from verity_jax import derive, trace
from verity_ml.recipes import llama
from verity_ml.train import pretrain
from verity_program import dataset
from verity_program.count import measure
from verity_program.frontend import read, write


class Dataset(unittest.TestCase):
    def test_round_trip(self):
        fn, args = pretrain(llama.llama405b, 2048, 8192)
        family, defs = derive(trace(fn, *args))
        data = write(family, defs)
        number, again = read(data)
        self.assertEqual(number, family.id)
        self.assertTrue(write(family, again) == data, "a file read and written again changes")
        self.assertEqual(measure(family, again), measure(family, defs))
        with tempfile.TemporaryDirectory() as d:
            dataset.save(d, "llama", family, defs, kind="training")
            (row,) = dataset.index(d)
        gates, _ = measure(family, defs)
        self.assertEqual(row["gates"], dict(gates.most_common()))
        self.assertEqual(row["boolean_gates"], 278268649883613004552246)
        self.assertGreater(row["by_call"]["matmul"]["boolean_gates"], 0.99 * row["boolean_gates"])

    def test_branches(self):
        from verity_program.frontend import Array, array, build, cond, gate
        from verity_program.gates import scalars

        family = scalars()

        def main(x):
            y = cond(x[0], lambda v: gate("fadd", v, v), lambda v: v, x[1])
            return Array(1, 1, y.wires) if hasattr(y, "wires") else y
        defs = build(family, main, array(2))
        found = dataset.analyze(write(family, defs))
        self.assertTrue(found["upper_bound"])
        self.assertEqual(found["gates"], {"fadd": 1})


if __name__ == "__main__":
    unittest.main()
