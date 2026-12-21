"""Model tests run independently of Verity and any training dataset."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from verity_ml.generate import generate
from verity_ml.recipes import deepseek, grpo, llama
from verity_ml.train import adamw, language_loss, pretrain


class Recipes(unittest.TestCase):
    def test_abstract(self):
        for model, n in (
            (llama.llama405b, 405853388800),
            (deepseek.deepseek_v3, 671026404352),
        ):
            fn, args = pretrain(model, 1, 4096)
            params = args[0][0]
            self.assertEqual(sum(x.size for x in jax.tree.leaves(params)), n)
            state, losses = jax.eval_shape(fn, *args)
            self.assertEqual(state[0], params)
            self.assertEqual(losses.shape, (1,))

    def test_train(self):
        for model in (llama.tiny, deepseek.tiny):
            p = model.init(4)
            tables = model.positions(4)
            rows = jnp.arange(10, dtype=jnp.int32).reshape(2, 1, 5)
            fn, _ = pretrain(model, 1, 4, steps=2)
            (end, _), losses = fn((p, adamw(0.0001).init(p)), tables, rows)
            self.assertTrue(np.isfinite(losses).all())
            self.assertFalse(np.array_equal(end["head"], p["head"]))
            x = rows[0, :, :4]
            np.testing.assert_allclose(
                model(p, tables, x)[:, :3],
                model(p, tables, x.at[:, 3].set(0))[:, :3],
                atol=1e-6,
            )

    def test_routing(self):
        model = deepseek.tiny
        moe = model.stages[-1][1]
        ids, weights = moe.route(jnp.ones((1, 1, 8)))
        np.testing.assert_array_equal(ids, [[[0, 1]]])
        np.testing.assert_allclose(weights.sum(-1), moe.scale)
        p = model.init(123)
        x = jnp.array([[2, 1, 2, 3, 4]])

        def evaluate(m):
            return jax.value_and_grad(language_loss(m))(p, m.positions(4), x)

        for a, b in zip(
            jax.tree.leaves(evaluate(model)),
            jax.tree.leaves(evaluate(deepseek.exhaustive(model))),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=2e-6)

    def test_group_update(self):
        model = llama.tiny
        p = model.init(6)
        tables = model.positions(4)
        x = jnp.array([[2, 1]])
        y = jnp.array([[7, 8]])
        noise = (
            jnp.zeros((2, 2, 32))
            .at[0, 0, 7]
            .set(100.0)
            .at[1, 0, 8]
            .set(100.0)
            .at[:, 1, 9]
            .set(100.0)
        )
        tokens, actions = generate(model, p, tables, x.repeat(2, 0), noise)
        np.testing.assert_array_equal(tokens, [[2, 1, 7, 8], [2, 1, 9, 9]])
        np.testing.assert_array_equal(actions, tokens[:, 2:])
        fn, _ = grpo.grpo(model, 1, 2, completion=2, group=2, epochs=2, rate=0.0001)
        (end, _), loss = fn((p, adamw(0.0001).init(p)), (tables, p), (x, y, noise))
        self.assertTrue(np.isfinite(loss).all())
        self.assertAlmostEqual(float(loss[0]), 0.0, places=5)
        self.assertLess(float(loss[1]), 0.0)
        self.assertFalse(np.array_equal(end["head"], p["head"]))
