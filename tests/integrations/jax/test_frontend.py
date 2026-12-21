"""Exact small oracles and large static counts, independent of the Torch frontend."""

import json
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from verity_jax import analyze, derive, trace

from verity.circuits import codec, count
from verity.circuits.defs import REGISTRY
from verity.circuits.evaluation.reference import evaluate_region
from verity.circuits.layout import Circuit, resolve


def check(fn, *args):
    """Compare every output word on exactly representable probes."""
    p = derive(trace(fn, *args), theta=[0])
    c = p.circuit
    values = {}
    for i, x in enumerate(jax.tree.leaves(args)):
        for ref, v in zip(
            p.input_coll(i).refs, np.asarray(x).view(np.uint32).flat, strict=True
        ):
            values[resolve(c.root_scope, ref)] = int(v)
    result = evaluate_region(c, c[:], values)
    got = [result[resolve(c.root_scope, r)] for r in c.root.body.ret]
    expected = [
        int(v)
        for y in jax.tree.leaves(fn(*args))
        for v in np.asarray(y).view(np.uint32).flat
    ]
    np.testing.assert_array_equal(got, expected)
    return p


class Frontend(unittest.TestCase):
    def test_embedding_transpose(self):
        def lookup(w, ids):
            rows = jax.lax.gather(
                w,
                ids[..., None],
                jax.lax.GatherDimensionNumbers(
                    offset_dims=(2,), collapsed_slice_dims=(0,), start_index_map=(0,)
                ),
                (1, 3),
            )
            return jnp.sum(rows), rows

        check(
            jax.value_and_grad(lookup, has_aux=True),
            jnp.arange(12, dtype=jnp.float32).reshape(4, 3),
            jnp.array([[3, 0, 3], [0, 0, 1]], jnp.int32),
        )
        with self.assertRaises(NotImplementedError):
            derive(trace(lambda i: i * i, jnp.arange(2, dtype=jnp.int32)))

    def test_compact_views(self):
        # Exercise both non-leading mapped axes and repeated unbatched arguments.
        x = jnp.arange(2 * 257 * 2 * 2, dtype=jnp.float32).reshape(2, 257, 2, 2)
        check(lambda x: x.transpose(0, 1, 3, 2), x)
        check(lambda x: jnp.broadcast_to(x[:, None], (2, 2, 257, 2, 2)), x)
        check(lambda x: jnp.concatenate((x, x), -1), x)
        check(lambda x: x @ x.T, jnp.ones((1, 257), jnp.float32))
        check(
            lambda x: jnp.argmax(x, -1), jnp.array([[1.0, 2.0, 2.0], [2.0, 1.0, 0.0]])
        )
        check(
            lambda x: jnp.arange(x.shape[0], dtype=jnp.int32),
            jnp.zeros((1025,), jnp.int32),
        )

    def test_reverse(self):
        def f(x):
            return jax.lax.scan(
                lambda acc, v: (acc + v, acc - v), jnp.float32(0.0), x, reverse=True
            )

        check(f, jnp.arange(7, dtype=jnp.float32))

    def test_products(self):
        x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
        check(lambda a, b: a @ b, x, x.swapaxes(1, 2))
        check(lambda a, b: jnp.einsum("abc,dcb->ad", a, b), x, x.swapaxes(1, 2))
        check(lambda a, b: a @ b, x[0, 0], x[0, 1])
        check(lambda a, b: jnp.outer(a, b), x[0, 0], x[0, 1])

    def test_implicit_broadcast(self):
        x = jnp.ones((2, 16, 8))
        graph = analyze(trace(lambda x, g: x * g, x, x[0, 0]))
        self.assertEqual(list(graph["nodes"][-1]["broadcast_uses"].values()), [32])

    def test_wiring(self):
        x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
        check(
            lambda a, b: (a.transpose(2, 0, 1), a.sum((0, 2)), a + b, a.max(1)), x, x[0]
        )
        check(lambda a: jnp.broadcast_to(a, (5, 2, 3, 4)), x)

    def test_scan(self):
        def f(w, bias, x):
            def step(carry, row):
                a, b = carry
                z = row * a + bias
                return (a + 1, b + z), (b, z, z.sum())

            return jax.lax.scan(step, (w, w), x)

        x = jnp.arange(6, dtype=jnp.float32).reshape(3, 2)
        check(f, x[0], x[1], x)
        check(
            lambda a: jax.lax.scan(lambda c, _: (c + 1, None), a, None, length=3)[0], x
        )

    def test_scaling(self):
        def make(n):
            def f(w, x):
                return jax.lax.scan(lambda c, v: (c + v @ c, c), w, x)

            return trace(
                f,
                jax.ShapeDtypeStruct((2, 2), jnp.float32),
                jax.ShapeDtypeStruct((n, 2, 2), jnp.float32),
            )

        with patch.object(Circuit, "gates", side_effect=AssertionError("expanded")):
            sizes = []
            for n in (1, 100000):
                graph = make(n)
                summary = analyze(graph)["summary"]
                self.assertEqual(summary["macs"], 8 * n)
                program = derive(graph, theta=[0])
                cost = count.count(program)[codec.descriptor_id(program.root)]
                raw = b"".join(codec.descriptor_chunks(program))
                codec.decode_program(json.loads(raw), REGISTRY)
                sizes.append((summary["sites"], cost.gates, len(raw)))
            self.assertEqual(sizes[0][0], sizes[1][0])
            self.assertEqual(sizes[1][1], 100000 * sizes[0][1])
            self.assertLess(sizes[1][2] - sizes[0][2], 1000)

    def test_refusals(self):
        x = jnp.ones(2)
        for f in (jnp.sin, lambda a: a + x, lambda a: a.astype(jnp.int32)):
            with self.assertRaises(NotImplementedError):
                derive(trace(f, x))
        with self.assertRaises(NotImplementedError):
            analyze(
                trace(
                    lambda a: jax.lax.cond(
                        a.sum() > 0, lambda x: x * x, lambda x: x + x, a
                    ),
                    x,
                )
            )
