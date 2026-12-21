"""Score a shared functional learner at selected prefixes without resetting its state."""

import math

import jax
import jax.numpy as jnp
import optax
from verity_ml.train import learner, optimizer

from . import require
from .programs.functional import (
    adapt,
    materialize,
    merge,
    objective,
)
from .programs.updates import PROGRAMS, phases


def cosine_multiplier(step, total, length):
    require(0 < step <= total and 0 <= length <= total, "invalid decay schedule")
    offset = max(0, step - 1 - (total - length))
    return 0.55 + 0.45 * math.cos(math.pi * offset / max(length, 1))


def scorer(model, panel):
    loss = objective(model, "full")

    @jax.jit
    def measure(p, x):
        return jax.lax.map(lambda row: loss(p, {}, row), x).mean() / jnp.log(2.0)

    def score(p):
        value = float(measure(p, panel))
        require(math.isfinite(value), "nonfinite validation")
        return round(value, 6)

    return score


def train(
    model,
    start,
    batches,
    rate,
    checks,
    score,
    *,
    arm="full",
    cooldown=0,
    seed=0,
    replay=None,
):
    n = len(batches)
    rule = PROGRAMS[arm]
    require(
        checks and checks == sorted(set(checks)) and 0 < checks[0] and checks[-1] == n,
        "invalid checkpoints",
    )
    require(not rule.terminal or checks == [n], "terminal score required")
    require(
        0 <= cooldown <= n and (not cooldown or arm in ("full", "radam")),
        "invalid cooldown",
    )
    p, f = adapt(start, arm, seed)
    weights = None
    scores = []
    done = 0
    for size, lr, algorithm, acc in phases(arm, n, rate):
        end = done + size
        if rule.dense:
            dense = (rule.dense == "first") == (done == 0)
            weights = weights if weights is not None else f | p
            p = {k: v for k, v in weights.items() if k.endswith((".a", ".b")) != dense}
            f = {k: v for k, v in weights.items() if k not in p}
        if cooldown:
            lr = lambda i: (
                rate
                * (
                    0.55
                    + 0.45
                    * jnp.cos(jnp.pi * jnp.maximum(i - n + cooldown, 0) / cooldown)
                )
            )
        if algorithm == "readout":
            tx = optax.chain(
                optax.clip_by_global_norm(1.0),
                optax.partition(
                    {
                        k: optax.adamw(r, b2=0.95, weight_decay=0.01)
                        for k, r in (("matrix", lr), ("vector", 0.003))
                    },
                    {k: "matrix" if v.ndim == 2 else "vector" for k, v in p.items()},
                ),
            )
        else:
            tx = optimizer(algorithm, lr)
        if acc:
            tx = optax.MultiSteps(tx, size)
        advance = jax.jit(learner(objective(model, arm), tx))
        state = (p, tx.init(p))
        stops = {i for i in checks if done < i <= end} | {end}
        if replay and done < n - 1 < end:
            stops.add(n - 1)
        for stop in sorted(stops):
            if replay and done == n - 1:
                replay(state[0], f, batches[done])
            # Limit resident batches and reuse one compiled body across long runs.
            while done < stop:
                j = min(stop, done + 64)
                state, losses = advance(state, f, batches[done:j])
                require(bool(jnp.isfinite(losses).all()), "nonfinite training loss")
                done = j
            p = state[0]
            weights = materialize(p, f, arm, terminal=True)
            if stop in checks:
                scores.append(score(merge(weights)))
    return merge(weights), scores
