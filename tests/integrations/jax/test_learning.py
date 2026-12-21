"""Training probes that require the optional Optax extra."""

import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax
from learning.compiler import reference_values
from learning.experiments.jax_training import RECIPES, example
from learning.programs.functional import learner, next_byte
from verity_jax import analyze, derive, glue, trace

from verity.circuits import codec, count
from verity.circuits.layout import resolve


def evaluate(fn, args):
    program = derive(trace(fn, *args), theta=range(len(jax.tree.leaves(args[0][0]))))
    circuit = program.circuit
    inputs = [
        np.asarray(x).view(np.uint32).flatten().tolist() for x in jax.tree.leaves(args)
    ]
    values = reference_values(program, inputs)
    actual = np.array(
        [values[resolve(circuit.root_scope, r)] for r in circuit.root.body.ret],
        dtype=np.uint32,
    ).view(np.float32)
    expected = np.concatenate(
        [np.asarray(x).flatten() for x in jax.tree.leaves(fn(*args))]
    )
    assert count.count(program)[codec.descriptor_id(program.root)].gates > 0
    return actual, expected


class Learning(unittest.TestCase):
    def test_next_byte(self):
        tx = optax.sgd(0.125)
        w = jnp.zeros((4, 4))
        x = jnp.eye(4)[:2, None]
        actual, expected = evaluate(
            learner(next_byte, tx), ((w, tx.init(w)), {}, (x, x[::-1]))
        )
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_reference(self):
        fn, (state, frozen, _) = example("reference", 4, 1, 3, 1, 1, "plain", 0.001)
        x = jax.nn.one_hot(jnp.arange(4), 256)
        actual, expected = evaluate(
            fn, (state, frozen, (x[None, None, :-1], x[None, None, 1:]))
        )
        np.testing.assert_allclose(
            actual, expected, atol=2e-6, rtol=1e-5, equal_nan=False
        )

    def test_matrix_work(self):
        # Paired PyTorch 2.14 counts at the same batch and architecture.
        expected = {
            "full": 8454144,
            "scale": 5668864,
            "scale-norm-4bit": 5832704,
            "spread": 6909952,
            "gqa": 8454144,
            "experts": 8527872,
            "distill": 11272192,
            "rollout": 30457344,
        }
        for name in RECIPES:
            with self.subTest(name=name):
                fn, args = example(name, 32, 6, 16, 2, 3, "adamw", 0.001)
                report = analyze(trace(fn, *args))
                json.dumps(report)
                if name in expected:
                    self.assertEqual(report["summary"]["macs"], 3 * expected[name])
                self.assertEqual(report["nodes"][0]["length"], 3)

    def test_rollout_reward(self):
        train, (state, frozen, _) = example("rollout", 8, 1, 4, 1, 1, "plain", 0.001)
        prefix = jnp.ones((1, 1, 1), jnp.int32)
        labels = jnp.ones((1, 1, 4), jnp.int32)
        noise = jnp.zeros((1, 1, 4, 256)).at[..., 1].set(100)
        (after, _), loss = train(state, frozen, (prefix, labels, noise))
        self.assertGreater(float(loss[0]), 0)
        self.assertFalse(np.array_equal(state[0]["vocab"], after["vocab"]))

    def test_cut(self):
        x = jnp.ones((2, 2))
        report = analyze(
            trace(lambda x, b: jax.jit(lambda y, z: y + z)(x @ x, b), x, x)
        )
        cut = glue(report, *report["outputs"])
        self.assertEqual(cut["boundary"], ["0.0", "in1"])
