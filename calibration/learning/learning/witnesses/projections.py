"""Literal BF16 projection witnesses. No values from a future update are free."""

from functools import lru_cache
from math import prod

import torch

from .. import require
from ..matrices import macs, products
from ..programs.transformer import Decoder
from ..programs.updates import Adapter, Ternary, adapt, phases

WORD = 16
WIDTH, DEPTH, BATCH, CONTEXT = 256, 6, 64, 256
ADVICE = 2**20


def sources(model):
    """Yield effective projection name, shape, is additional, can change after this batch."""
    extra = {m for a in model.modules() if isinstance(a, Adapter) for m in (a.a, a.b)}
    quantized = {m.base: m.latent for m in model.modules() if isinstance(m, Ternary)}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            yield (
                name,
                tuple(m.weight.shape),
                m in extra,
                quantized.get(m, m.weight).requires_grad,
            )
    yield (
        "vocab",
        tuple(model.vocab.weight.shape),
        False,
        model.vocab.weight.requires_grad,
    )


@lru_cache(None)
def schedule(arm, steps, width=WIDTH, depth=DEPTH):
    """One row per matrix. Changes after the last forward need no reconstruction."""
    with torch.device("meta"):
        model = adapt(Decoder(width, depth, 1), arm)
        matrices = {}
        start = 0
        for n, _, opt, accumulate in phases(model, arm, steps, 0.003):
            end = start + n
            for name, shape, extra, changes in sources(model):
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
    return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.bfloat16)


def check(plan, advice, initial, trace, payload):
    """Check covered words bitwise, including sign bits. No inference about uncovered words."""
    bits, _ = coverage(plan, advice)
    require(
        len(trace) == plan["steps"]
        and payload.dtype == torch.bfloat16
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
        require(expected.dtype == torch.bfloat16, "expected BF16 source")
        for batch in range(first, stop):
            w = trace[batch][name]
            require(
                w.dtype == torch.bfloat16
                and tuple(w.shape) == tuple(plan["matrices"][name]["shape"])
                and torch.equal(
                    w.flatten()[:take].view(torch.int16), expected.view(torch.int16)
                ),
                "projection mismatch",
            )
