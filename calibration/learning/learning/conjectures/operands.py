"""Upper bounds on the fraction of hard post-update projection MACs."""

import json
from itertools import product

from .. import corpus, require
from ..witnesses import tiles


def affordable(r, b, t, rates, bits):
    """Largest h whose unavoidable distinct inputs fit the advice budget."""
    w, a, s = rates
    lo, hi = 0, r * b * t + 1
    while hi - lo > 1:
        h = (lo + hi) // 2
        charge = w * ((h + t - 1) // t) + a * ((h + b - 1) // b) + s * max(0, h - t * b)
        if charge <= bits:
            lo = h
        else:
            hi = h
    return lo


def group(m, r, n, c, rates):
    w, a, s = rates
    t = m["context"]
    size = r * n * t
    count, shape = tiles.search(dict(m, groups=[dict(rows=r, cols=n)]), c, w)
    weights = (count * t, "weights", *shape[0])
    arithmetic = (size, "none", 0, 0)
    joint = arithmetic
    # Adjacent hard MACs expose both the inputs and output of one FMA.
    if r >= 2 and c >= m["fma"]:
        first = w + a + s > 64
        later = w + a + 2 * s > 96
        if later:
            limit = (r + 1) // 2 if first else 1 + r // 2
        else:
            limit = r - int(first)
        arithmetic = min(arithmetic, (limit * n * t, "adjacency", 0, 0))
    for b in tiles.divisors(n):
        prefix = t * b * (r - 1) * m["fma"]
        if prefix > c:
            continue

        # Supply activations. Supply weights directly or regenerate via SGD.
        def bound(words):
            return (n // b) * affordable(r, b, t, rates, 32 * (t * r + words))

        arithmetic = min(arithmetic, (bound(r * b), "literal", r, b))
        if prefix + r * b * m["per_weight"] <= c:
            joint = min(joint, (bound(t * (r + b)), "sgd", r, b))
    return weights[0], arithmetic[0], min(weights, arithmetic, joint)


def search(m, c, rates):
    require(
        len(rates) == 3
        and rates[0] > 0
        and all(type(x) is int and 0 <= x <= 32 for x in rates),
        "invalid rates",
    )
    shapes = [(g["rows"], g["cols"]) for g in m["groups"]]
    choices = {k: group(m, *k, c, rates) for k in set(shapes)}
    rows = [choices[k] for k in shapes]
    total = m["words"] * m["context"]
    return dict(
        c=c,
        beta=rates,
        weights=sum(x for x, _, _ in rows) / total,
        arithmetic=sum(x for _, x, _ in rows) / total,
        combined=sum(x[0] for _, _, x in rows) / total,
        certificates=[x for _, _, x in rows],
    )


def analyze(root):
    for key, rows, m in tiles.measurements(root, joint=True):
        grid = [
            search(m, c, rates)
            for c in (m["fma"], *tiles.BUDGETS)
            for rates in product(
                (16, 24, 32), (0, 8, 16, 24, 32), (0, 4, 8, 16, 24, 32)
            )
        ]
        artifact = corpus.store(
            root, "witnesses", dict(circuit=key, measurement=m, frontier=grid)
        )
        for point in grid:
            print(
                json.dumps(
                    dict(
                        circuit=key,
                        witness=artifact,
                        context=m["context"],
                        passes=sum(r["success"] for r in rows),
                        runs=len(rows),
                        **{k: v for k, v in point.items() if k != "certificates"},
                    )
                )
            )
