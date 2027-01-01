"""A period of training: its program and its runs, each a `verity_program.execution.Execution`.

`step(stored, state, batch, fresh) -> state, answers` is the one description. XLA compiles it and runs it once for each batch,
so the verifier can send a step's fresh words after the step before it has ended. The program is the same step in a loop.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import Literal
from verity_program.frontend import write

from . import lower


def words(tree):
    """Bit patterns, in JAX's order."""
    flat = [np.asarray(x) for x in jax.tree.leaves(tree)]
    return [int(w) for x in flat for w in (x if x.dtype == bool else x.view(np.uint32)).ravel()]


class Training:
    def __init__(self, step, stored, state, batch, fresh, steps, copies=2):
        """One period is `steps` steps. `batch` is an example, and `fresh` how many 16-bit words a step is sent."""

        def period(stored, state, batches, fresh):
            return jax.lax.scan(lambda s, x: self.step(stored, s, *x), state, (batches, fresh))

        step.__name__ = "step"
        self.step, self.stored, self.steps, self.copies = jax.jit(step), stored, steps, copies
        like = jax.tree.map(lambda x: jax.ShapeDtypeStruct((steps, *x.shape), x.dtype), (batch, jnp.zeros(fresh, jnp.int32)))
        self.graph = jax.make_jaxpr(step)(stored, state, batch, jnp.zeros(fresh, jnp.int32))
        self.family, defs = lower.program(jax.make_jaxpr(period)(stored, state, *like), ("step",))
        self.program = write(self.family, defs)

    def run(self, state, batches, verifier):
        """`verifier` is a `verity_program.execution.Verifier`."""
        start, kept, fresh, answers = state, {}, [], []
        for t, batch in enumerate(batches):
            if t % self.copies == 0:
                kept[t] = state
            fresh.append(jnp.asarray(verifier(t, answers[-1] if answers else None), jnp.int32))
            state, said = self.step(self.stored, state, batch, fresh[-1])
            answers.append(said)
        return Run(self, start, list(batches), fresh, state, answers, kept)


@dataclasses.dataclass
class Run:
    model: Training
    start: object
    batches: list
    fresh: list
    end: object
    answers: list
    kept: dict  # the state before some steps
    advice = ""  # no branch in a step

    @property
    def inputs(self):
        return words((self.model.stored, self.start, jnp.stack(self.batches), jnp.stack(self.fresh)))

    @property
    def outputs(self):
        return words((self.end, jax.tree.map(lambda *x: jnp.stack(x), *self.answers)))

    def kernels(self, name=""):
        """Every kernel call of the run, or those of operations with this in their name."""
        named = lambda e: e.params["name"] if e.primitive.name == "jit" else e.primitive.name
        each = [k for k, (e, _) in enumerate(launches(self.model.graph)) if name in named(e)]
        return [(("step", t), ("kernel", k)) for t in range(self.model.steps) for k in each]

    def materialize(self, calls):
        """The values at the edges of these kernel calls, made again from the closest state kept."""
        made, self.replayed = {}, 0
        for t in sorted({c[0][1] for c in calls}):
            at = max(k for k in self.kept if k <= t)
            state = self.kept[at]
            for s in range(at, t):
                state, _ = self.model.step(self.model.stored, state, self.batches[s], self.fresh[s])
                self.replayed += 1
            args = jax.tree.leaves((self.model.stored, state, self.batches[t], self.fresh[t]))
            made[t] = [ports for _, ports in launches(self.model.graph, args)]
            self.replayed += 1
        return [made[t][k] for (_, t), (_, k) in calls]


def launches(graph, args=None):
    """Each kernel call of a step in the order of the program: its equation, and its ports if the step's inputs are given."""

    def visit(graph, args):
        g = graph.jaxpr
        env = dict(zip(g.invars, args)) if args else {}

        def get(v):
            return jnp.asarray(v.val, v.aval.dtype) if isinstance(v, Literal) else env.get(v)

        for e in g.eqns:
            xs, p, name = list(map(get, e.invars)), e.params, e.primitive.name
            if name == "scan":
                s, c = p["num_consts"], p["num_carry"]
                state, rows = xs[s : s + c], []
                for i in reversed(range(p["length"])) if p["reverse"] else range(p["length"]):
                    out = yield from visit(p["jaxpr"], args and [*xs[:s], *state, *(x[i] for x in xs[s + c :])])
                    state = out[:c]
                    rows.append(out[c:])
                rows = rows[::-1] if p["reverse"] else rows
                ys = args and [*state, *(jnp.stack(x) for x in zip(*rows))]
            elif name == "jit" and p["name"] not in lower.SUPPLIED:
                ys = yield from visit(p["jaxpr"], args and xs)
            else:
                ys = args and e.primitive.bind(*xs, **p)
                ys = ys if e.primitive.multiple_results else [ys]
                if name not in lower.MOVES:
                    yield e, args and (words([x for x, v in zip(xs, e.invars) if not isinstance(v, Literal)]), words(ys))
            if args:
                env.update(zip(e.outvars, ys, strict=True))
        return list(map(get, g.outvars))

    return visit(graph, args)
