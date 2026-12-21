"""Exact readout replay cost for the two projections of a squared feedforward layer."""

import json

from .. import require
from ..witnesses import tiles


def demand(profile, c, pairs=1):
    """Minimum FP32 words supplied for all MAC inputs of the selected pairs."""
    require(
        type(c) is int
        and c >= 0
        and type(pairs) is int
        and 1 <= pairs <= profile["depth"],
        "invalid replay request",
    )
    t, d = profile["context"], profile["width"]
    fma = profile["fma"]
    square = fma + profile["mul"]
    fixed = pairs * (4 * d * d + t * d)
    sums = pairs * t * ((d - 1) * 2 * d + (2 * d - 1) * d)
    hidden = pairs * t * 2 * d
    # First replay the requested prefix sums. Then finish the first dots
    # and square their results. Each saving is one word.
    replayed = min(sums, c // fma)
    squared = min(hidden, (c - replayed * fma) // square)
    return dict(
        c=c,
        pairs=pairs,
        weights_and_inputs=fixed,
        accumulators=sums - replayed,
        activations=hidden - squared,
        supplied=fixed + sums + hidden - replayed - squared,
        gates=replayed * fma + squared * square,
    )


def gradient_witness(m, c, pairs=1):
    """Rebuild both matrices from gradient factors, then replay with the remainder."""
    profile = m["replay"]
    t, d = profile["context"], profile["width"]
    weights = 4 * d * d * pairs
    update = weights * m["per_weight"]
    if update > c:
        return None
    rest = demand(profile, c - update, pairs)
    # Each of the two gradients has factors with t*(d+2*d) words.
    words = rest["supplied"] - weights + 6 * pairs * t * d
    return dict(gates=update + rest["gates"], bits=32 * words)


def analyze(root):
    for key, rows, m in tiles.measurements(root, replay=True):
        profile = m["replay"]
        for pairs in sorted({1, profile["depth"]}):
            for c in (0, *tiles.BUDGETS):
                print(
                    json.dumps(
                        dict(
                            circuit=key,
                            passes=sum(r["success"] for r in rows),
                            runs=len(rows),
                            gradient=gradient_witness(m, c, pairs),
                            **profile,
                            **demand(profile, c, pairs),
                        )
                    )
                )
