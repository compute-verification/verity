"""Cover the forward BF16 projection FMAs in a saved build with independent decoders."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from math import prod
from pathlib import Path

from .. import compiler, corpus, require
from .projections import WORD, spans

# One selector, a sign, fifteen high fraction bits and a shared eight-bit field.
FIRST_BITS = 25
FIRST_GATES = 17


class NoCover(ValueError):
    """No regular grid fits these budgets."""


def encode_first(value):
    """FP32 bit pattern of BF16 x BF16 + 0. Only a subnormal can have low bits."""
    exponent = (value >> 23) & 255
    require(
        0 <= value < 2**32 and (not exponent or not value & 255), "unexpected first sum"
    )
    return (
        ((value >> 31) << 24)
        | ((value >> 8 & 32767) << 9)
        | (bool(exponent) << 8)
        | (exponent or value & 255)
    )


def decode_first(code):
    require(0 <= code < 2**FIRST_BITS, "invalid first sum code")
    sign = code >> 24
    fraction = code >> 9 & 32767
    normal = code >> 8 & 1
    field = code & 255
    # Sixteen ANDs and one shared inversion. Shifts and concatenation are wiring.
    return (
        (sign << 31)
        | ((field if normal else 0) << 23)
        | (fraction << 8)
        | (0 if normal else field)
    )


def chain(raw, d):
    """Check a compact reference dot once, including both casts and the incoming sum."""
    compiler.imports()
    from verity.circuits import codec, count
    from verity.circuits.layout import resolve
    from verity.circuits.restrict import program

    p = program(raw)
    circ = p.circuit
    prices = count.count(p)

    def check(i, name, args):
        gate = circ.gate(i)
        require(
            gate.prim.id == name and tuple(gate.operands) == args,
            "unexpected dot wiring",
        )
        return prices[codec.descriptor_id(gate.prim)].gates

    for i in range(2 * d):
        require(
            check(i, "Input16_v1", ()) == 0
            and check(2 * d + i, "Bf16ToF32_v1", (i,)) == 0,
            "nonfree BF16 input",
        )
    require(check(4 * d, "Const32[0x00000000]_v1", ()) == 0, "nonzero start")
    costs = {
        check(4 * d + i + 1, "F32Fma_v1", (2 * d + i, 3 * d + i, 4 * d + i))
        for i in range(d)
    }
    require(
        len(costs) == 1
        and circ.size == 5 * d + 2
        and resolve(circ.root_scope, p.root.body.ret[0]) == 5 * d + 1,
        "unexpected reduction",
    )
    check(5 * d + 1, "F32ToBf16Rn_v1", (5 * d,))
    return costs.pop()


def ceildiv(x, y):
    return (x + y - 1) // y


def strip(m, n, length, weight, state, c, k, fma):
    """Minimum regular grid count at one depth interval. Last tiles may be smaller."""
    row_bits = WORD * length
    per_dot = length * fma + (FIRST_GATES if state == FIRST_BITS else 0)
    best = None
    for rows in range(1, min(m, k // row_bits, c // per_dot) + 1):
        per_col = weight * length + rows * state
        cols = min(n, c // (rows * per_dot))
        if per_col:
            cols = min(cols, (k - rows * row_bits) // per_col)
        if not cols:
            break
        cand = (ceildiv(m, rows) * ceildiv(n, cols), rows, cols)
        if best is None or cand < best:
            best = cand
    return best


def verify(shape, weight, parts, c, k, fma):
    """Check coverage and worst-case budgets arithmetically, without expanding tiles."""
    m, d, n = shape
    start = blocks = 0
    bits = Counter()
    for length, rows, cols, state in parts:
        require(0 < length <= d - start and 0 < rows <= m and 0 < cols <= n, "bad tile")
        require(
            state == (32 if start else 0) or (start == 1 and state == FIRST_BITS),
            "bad state",
        )
        require(
            length * (rows * WORD + cols * weight) + state * rows * cols <= k,
            "bit budget",
        )
        require(
            rows * cols * (length * fma + (FIRST_GATES if state == FIRST_BITS else 0))
            <= c,
            "gate budget",
        )
        nr, nc = ceildiv(m, rows), ceildiv(n, cols)
        blocks += nr * nc
        bits.update(
            weight=weight * length * n * nr,
            activation=WORD * length * m * nc,
            accumulator=state * m * n,
        )
        start += length
    require(start == d, "incomplete depth")
    return dict(blocks=blocks, bits=dict(bits))


@lru_cache(None)
def cover(shape, weight, c, k, fma):
    """Minimize blocks over depth intervals, each using a regular token x output grid."""
    m, d, n = shape
    require(min(m, d, n, c, k, fma) > 0 and weight in (0, WORD), "invalid projection")

    @lru_cache(None)
    def grid(length, state):
        return strip(m, n, length, weight, state, c, k, fma)

    # Solve a suffix with arbitrary incoming FP32 states. The initial strip
    # starts from zero. Only a cut after the first term admits the 25-bit code.
    def best(depth, states):
        choice = None
        for length in range(1, min(depth, k // (WORD + weight), c // fma) + 1):
            tail = suffix[depth - length]
            if tail is None:
                continue
            for state in states:
                tile = grid(length, state)
                if tile:
                    count, rows, cols = tile
                    candidate = (count + tail[0], (length, rows, cols, state))
                    if choice is None or candidate < choice:
                        choice = candidate
        return choice

    suffix = [(0, None)]
    for depth in range(1, d):
        suffix.append(best(depth, (32,)))
    ordinary = best(d, (0,))
    if d > 1:
        suffix[-1] = best(d - 1, (32, FIRST_BITS))
    answer = best(d, (0,))
    if answer is None:
        raise NoCover("no feasible regular cover")
    parts = []
    left = d
    while left:
        part = answer[1] if left == d else suffix[left][1]
        parts.append(part)
        left -= part[0]
    proof = verify(shape, weight, parts, c, k, fma)
    require(proof["blocks"] == answer[0], "inconsistent grid")
    return dict(**proof, parts=parts, literal_blocks=ordinary[0] if ordinary else None)


def analyze(root, row, c, k, price):
    plan = corpus.read(root, "witnesses", row["witness"])
    matrices = plan["matrices"]
    require(
        plan["steps"] == row["steps"] == sum(p["batches"] for p in row["phases"]),
        "phase mismatch",
    )
    # An initial checkpoint word is free. Any other weight is charged in
    # every block reading it, even if the global weights-only witness sent it once.
    free = {name: stop for name, _, stop, _, offset in spans(plan, 0) if offset is None}
    counts = Counter()
    start = 0
    for phase in row["phases"]:
        end = start + phase["batches"]
        graph = corpus.read(root, "graphs", phase["graph"])
        seen = set()
        for op in graph["products"]:
            if "projection" not in op:
                continue
            name = op["projection"]
            m, d, n = op["shape"]
            require(
                name not in seen
                and op["copies"] == 1
                and op["dtype"] == "torch.bfloat16"
                and matrices[name]["shape"] == [n, d],
                "invalid projection",
            )
            seen.add(name)
            boundary = max(start, min(end, free.get(name, 0)))
            for weight, times in [(0, boundary - start), (WORD, end - boundary)]:
                if times:
                    counts[(m, d, n), weight, op["circuit"]] += times
        require(seen == matrices.keys(), "missing projection")
        start = end
    macs = blocks = all_paid = initial = 0
    literal = 0
    profiles = []
    for (shape, weight, key), copies in sorted(counts.items()):
        fma = price(key, shape[1])
        result = cover(shape, weight, c, k, fma)
        if all_paid is not None:
            try:
                all_paid += copies * cover(shape, WORD, c, k, fma)["blocks"]
            except NoCover:
                all_paid = None
        macs += copies * prod(shape)
        if weight == 0:
            initial += copies * prod(shape)
        blocks += copies * result["blocks"]
        if literal is not None:
            literal = (
                None
                if result["literal_blocks"] is None
                else literal + copies * result["literal_blocks"]
            )
        profiles.append(
            dict(
                shape=shape,
                weight_bits=weight,
                circuit=key,
                copies=copies,
                fma=fma,
                **result,
            )
        )
    require(macs == row["projection_macs"], "projection count mismatch")
    return dict(
        arm=row["arm"],
        steps=row["steps"],
        lr=row["lr"],
        c=c,
        k=k,
        projection_macs=macs,
        initial_macs=initial,
        all_paid_blocks=all_paid,
        literal_blocks=literal,
        blocks=blocks,
        profiles=profiles,
    )


def main(argv):
    p = argparse.ArgumentParser(
        prog="verity calibrate learning projection-cover", description=__doc__
    )
    p.add_argument("run", type=Path)
    p.add_argument("--c", type=int, default=536_700_000_000_000)
    p.add_argument("--k", type=int, default=65_536)
    a = p.parse_args(argv)

    @lru_cache(None)
    def price(key, d):
        return chain(corpus.read_bytes(a.run, "circuits", key), d)

    with (a.run / "evaluations.jsonl").open() as file:
        for line in file:
            print(
                json.dumps(analyze(a.run, json.loads(line), a.c, a.k, price)),
                flush=True,
            )
