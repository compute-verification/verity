"""Literal BF16 projection witnesses. No values from a future update are free."""

from functools import lru_cache
from math import prod

import jax.numpy as jnp

from .. import require
from ..matrices import macs, products
from ..programs.decoder import Decoder
from ..programs.functional import adapt
from ..programs.updates import PROGRAMS, phases

WORD = 16
WIDTH, DEPTH, BATCH, CONTEXT = 256, 6, 64, 256
ADVICE = 2**20


def sources(p, f, depth):
    weights = f | p
    for i in range(depth):
        for op in ("qkv", "out", "up", "down"):
            key = f"blocks.{i}.{op}"
            for suffix in ("", ".a", ".b"):
                name = key + suffix
                if name in weights:
                    yield (
                        name,
                        weights[name].shape[::-1],
                        bool(suffix),
                        name in p or name + ".delta" in p,
                    )
    yield "vocab", weights["vocab"].shape, False, "vocab" in p


@lru_cache(None)
def schedule(arm, steps, width=WIDTH, depth=DEPTH):
    p, f = adapt(Decoder(width, depth, 1).init(0), arm, 0)
    matrices = {}
    start = 0
    for n, _, opt, accumulate in phases(arm, steps, 0.003):
        end = start + n
        dense = PROGRAMS[arm].dense
        swapped = dense and ((dense == "first") == (start == 0))
        for name, shape, extra, changes in sources(
            f if swapped else p, p if swapped else f, depth
        ):
            matrix = matrices.setdefault(
                name, dict(shape=shape, extra=extra, changes=[])
            )
            if changes and opt != "readout":
                matrix["changes"].append((end if accumulate else start + 1, end))
        start = end
    return dict(steps=steps, matrices=matrices)


def spans(plan, advice):
    """Half-open zero-based batches sharing a version. Supply its row-major prefix once."""
    require(advice >= 0, "negative advice")
    versions = []
    for name, m in plan["matrices"].items():
        first = 0
        for lo, hi in m["changes"]:
            for stop in range(lo, min(hi + 1, plan["steps"])):
                versions.append((name, first, stop))
                first = stop
        versions.append((name, first, plan["steps"]))
    used = 0
    # Every word costs the same. Spend the budget on the most reused versions first.
    for name, first, stop in sorted(versions, key=lambda v: (v[1] - v[2], v[0], v[1])):
        m = plan["matrices"][name]
        words = prod(m["shape"])
        free = first == 0 and not m["extra"]
        take = words if free else min(words, advice // WORD - used)
        yield name, first, stop, take, None if free else used
        if not free:
            used += take


def coverage(plan, advice):
    used = missing = 0
    for name, first, stop, take, offset in spans(plan, advice):
        if offset is not None:
            used += take
        missing += (prod(plan["matrices"][name]["shape"]) - take) * (stop - first)
    return used * WORD, missing


@lru_cache(None)
def profile(arm, batch=BATCH):
    """Each forward projection matrix is applied once per token in this family."""
    matrices = schedule(arm, 3)["matrices"].values()
    total = sum(prod(m["shape"]) for m in matrices)
    extra = sum(prod(m["shape"]) for m in matrices if m["extra"])
    trained = sum(prod(m["shape"]) for m in matrices if m["changes"])
    step, once, _ = products(arm, batch=batch)
    return total, trained, extra, macs(step), macs(once)


def witness(arm, steps, advice=ADVICE, *, batch=BATCH):
    """Report literal weight reuse for the build, independent of any hardness claim."""
    require(steps > 0 and advice >= 0, "invalid witness budget")
    require(type(batch) is int and 1 <= batch <= BATCH, "invalid continuation batch")
    total, _, _, update, fixed = profile(arm, batch)
    offset = products(arm, batch=batch)[2]
    sent, missing = coverage(schedule(arm, steps), advice)
    tokens = batch * CONTEXT
    return dict(
        macs=(steps - offset) * update + fixed,
        projection_macs=steps * total * tokens,
        advice_bits=sent,
        uncovered_macs=missing * tokens,
    )


def locate(plan, advice, name, batch, row, column):
    """The same word serves every token in this batch. Offsets are in BF16 words."""
    rows, cols = plan["matrices"][name]["shape"]
    require(
        0 <= batch < plan["steps"] and 0 <= row < rows and 0 <= column < cols,
        "invalid weight",
    )
    i = row * cols + column
    for key, start, end, take, offset in spans(plan, advice):
        if key == name and start <= batch < end:
            if offset is None:
                return ("initial", i)
            if i < take:
                return ("advice", offset + i)
            return ("uncovered", None)
    raise ValueError("missing projection")


def encode(plan, advice, trace):
    """Tiny-instance oracle. Trace maps projection names to BF16 matrices per batch."""
    chunks = []
    for name, first, _, take, offset in spans(plan, advice):
        if offset is not None and take:
            chunks.append(trace[first][name].flatten()[:take])
    return jnp.concatenate(chunks) if chunks else jnp.empty(0, dtype=jnp.bfloat16)


def check(plan, advice, initial, trace, payload):
    """Check covered words bitwise, including sign bits. No inference about uncovered words."""
    bits, _ = coverage(plan, advice)
    require(
        len(trace) == plan["steps"]
        and payload.dtype == jnp.bfloat16
        and payload.shape == (bits // WORD,),
        "invalid literal witness",
    )
    for name, first, stop, take, offset in spans(plan, advice):
        if not take:
            continue
        expected = (
            initial[name].flatten()
            if offset is None
            else payload[offset : offset + take]
        )
        require(expected.dtype == jnp.bfloat16, "expected BF16 source")
        for batch in range(first, stop):
            w = trace[batch][name]
            require(
                w.dtype == jnp.bfloat16
                and tuple(w.shape) == tuple(plan["matrices"][name]["shape"])
                and jnp.array_equal(
                    w.flatten()[:take].view(jnp.int16), expected.view(jnp.int16)
                ),
                "projection mismatch",
            )
