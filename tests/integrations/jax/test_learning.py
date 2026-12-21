"""Training probes that require the optional Optax extra."""

import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax
from learning.compiler import reference_values
from learning.experiments.jax_training import RECIPES, example
from learning.programs.functional import next_byte
from verity_jax import analyze, derive, glue, trace
from verity_ml.train import learner, optimizer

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

    def test_adamw_against_optax(self):

        expected = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(0.003, b2=0.95, weight_decay=0.01),
        )
        actual = optimizer("adamw", 0.003)

        def run(tx):
            p = jnp.array([0.5, 1.0, 2.0])
            state = tx.init(p)
            for scale in [0.0, 0.1, 10.0, -0.05] * 4:
                u, state = tx.update(p * scale, state, p)
                p = optax.apply_updates(p, u)
            return p

        np.testing.assert_allclose(run(actual), run(expected), atol=1e-6, rtol=1e-6)

    def test_indexed_adamw(self):
        fn, (state, frozen, _) = example("full", 4, 1, 2, 1, 1, "adamw", 0.001)
        actual, expected = evaluate(
            fn, (state, frozen, jnp.array([[[9, 9, 255]]], jnp.int32))
        )
        np.testing.assert_allclose(
            actual, expected, atol=2e-6, rtol=1e-5, equal_nan=False
        )

    def test_stacked_decoder(self):
        from verity_ml.layers import GQA, SwiGLU
        from verity_ml.models import Transformer
        from verity_ml.train import adamw, pretrain

        model = Transformer(4, 8, GQA(2, 1, 2), ((2, SwiGLU(4)),))
        p = model.init(63)
        fn, _ = pretrain(model, 1, 3)
        actual, expected = evaluate(
            fn,
            (
                (p, adamw(0.0001).init(p)),
                model.positions(3),
                jnp.array([[[1, 2, 1, 0]]]),
            ),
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
