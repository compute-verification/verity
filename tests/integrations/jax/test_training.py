"""Training through the interface vLLM has: two LoRA steps whose frozen weights come by forced reads and whose matrix products,
forward and backward, are forced ones."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from verity_jax import accounting, derive
from verity_jax.training import Training, launches
from verity_ml.layers import GQA, SwiGLU
from verity_ml.models import Transformer
from verity_ml.recipes import algorithms
from verity_ml.train import adamw
from verity_program.frontend import write
from verity_program.lean import apart, compare, execute


MODEL = Transformer(4, 8, GQA(2, 1, 2), ((1, SwiGLU(4)),))


def training(reads, multiplies, steps=2):
    fn, ((trained, _), _, _) = algorithms.recipe(MODEL, "lora", 1, 3, rate=0.01)
    draw = np.random.default_rng(1)
    trained = jax.tree.map(lambda s: jnp.asarray(0.5 * draw.standard_normal(s.shape), s.dtype), trained)
    base = jax.tree.map(lambda x: jnp.asarray(x, jnp.bfloat16).astype(jnp.float32), MODEL.init(5))
    batches = [jnp.asarray(draw.integers(0, 8, (1, 1, 4)), jnp.int32) for _ in range(steps)]
    held = jax.tree.map(lambda w: accounting.encode(w, draw), base) if reads else base

    def step(stored, state, batch, fresh):
        weights, tables = stored
        weights, receipts = accounting.reads(weights, fresh[:16]) if reads else (weights, [])
        train = accounting.replace(fn, accounting.forced) if multiplies else lambda _, *a: (fn(*a), [])
        (state, loss), checkpoints = train(fresh[16:].reshape(()), state, (weights, tables), batch)
        return state, (loss, receipts, checkpoints)

    state = trained, adamw(0.01).init(trained)
    model = Training(step, (held, MODEL.positions(3)), state, batches[0], 17, steps)
    return model, model.run(state, batches, lambda t, answers: draw.integers(0, 1 << 16, 17))


class Accounted(unittest.TestCase):
    def test_against_lean(self):
        losses = {}
        for reads, multiplies in ((False, False), (True, True)):
            with self.subTest(reads=reads, multiplies=multiplies):
                model, run = training(reads, multiplies)
                got = compare(model.program, model.family.tags, run, run.kernels())
                outputs, calls = apart(got, run)  # XLA rounds as it likes outside the accounted kernels
                self.assertLess(outputs, 1e-3)
                self.assertLess(calls, 1e-2)
                losses[reads] = np.ravel([a[0] for a in run.answers])
                if reads:
                    self.exact(model, run)

    def exact(self, model, run):
        """An accounted kernel gives exactly what its own program does."""
        equations, kinds = [e for e, _ in launches(model.graph)], {}
        calls = [c for name in ("forced_read", "drawn", "forced_matmul") for c in run.kernels(name)]
        for (_, (_, k)), ports in zip(calls, run.materialize(calls), strict=True):
            e = equations[k]
            kinds.setdefault((e.params["name"], *(v.aval.shape for v in (*e.invars, *e.outvars))), (e, []))[1].append(ports)
        self.assertEqual({name for name, *_ in kinds}, {"forced_read", "drawn", "forced_matmul"})
        for e, ports in kinds.values():
            like = [jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in e.invars]
            program = derive(jax.make_jaxpr(lambda *a, e=e: e.primitive.bind(*a, **e.params))(*like))
            self.assertEqual([r["outputs"] for r in execute(write(*program), [a for a, _ in ports], len(ports[0][1]))], [b for _, b in ports])


if __name__ == "__main__":
    unittest.main()
