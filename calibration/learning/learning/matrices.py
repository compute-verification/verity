"""Read projection and backward products from the learner's actual Jaxpr."""

from collections import Counter
from functools import lru_cache
from math import prod

import jax
import jax.numpy as jnp
from verity_jax import analyze, trace

from . import require
from .programs.decoder import Decoder
from .programs.functional import adapt, materialize, merge, objective
from .programs.updates import PROGRAMS


def pretraining_macs(row, steps):
    """Dense pre-training estimate, including both full attention products."""
    d, t = row["width"], row["context"]
    return (
        3
        * steps
        * row["batch"]
        * t
        * (row["depth"] * (12 * d * d + 2 * t * d) + 256 * d)
    )


def macs(shapes):
    return sum(prod(shape) * count for shape, count in shapes.items())


def dots(fn, *args):
    report = analyze(trace(fn, *args))
    return [
        (tuple(r["matrix"]["shape"]), r["matrix"]["copies"] * r["repeats"])
        for r in report["nodes"]
        if "matrix" in r
    ]


def shapes(ops):
    total = Counter()
    for shape, n in ops:
        total[shape] += n
    return total


def capture(loss, params, frozen, batch, readout=None):
    inputs = params, frozen, batch
    forward = shapes(dots(loss, *inputs))
    joint = shapes(dots(jax.value_and_grad(loss), *inputs))
    require(joint >= forward, "forward products changed during differentiation")
    return (
        forward,
        joint - forward,
        shapes(dots(readout, params, frozen)) if readout else Counter(),
    )


def inputs(arm, width, depth, batch, context, dense=False):
    model = Decoder(width, depth, context)
    p, f = adapt(model.init(0), arm, 0)
    if dense:
        p, f = f, p
    return (
        objective(model, arm),
        p,
        f,
        jax.ShapeDtypeStruct((batch, context + 1), jnp.int32),
    )


@lru_cache(None)
def operations(arm, width, depth, batch, context, dense=False):
    loss, p, f, x = inputs(arm, width, depth, batch, context, dense)
    forward = dots(loss, p, f, x)
    joint = dots(jax.value_and_grad(loss), p, f, x)
    require(joint[: len(forward)] == forward, "forward order changed")
    readout = dots(lambda p, f: merge(materialize(p, f, arm, terminal=True)), p, f)
    return forward, joint[len(forward) :], readout


def layout(arm, width=256, depth=6, batch=64, context=256):
    require(not PROGRAMS[arm].dense, "use products for multi-phase programs")
    return tuple(map(shapes, operations(arm, width, depth, batch, context)))


@lru_cache(None)
def products(arm, width=256, depth=6, batch=64, context=256):
    f, b, m = operations(arm, width, depth, batch, context)
    dense = PROGRAMS[arm].dense
    if dense:
        x, y, _ = operations(arm, width, depth, batch, context, True)
        m = x + y + m
    return shapes(f + b), shapes(m), int(bool(dense))
