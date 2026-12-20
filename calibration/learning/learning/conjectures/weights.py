"""Bound the MAC share of a jointly hard set using Boolean gate blocks."""

from collections import Counter
from fractions import Fraction

from .. import require


def measure(circuit, blocks):
    """The circuit is trusted exporter output. Only gate IDs come from the attack."""
    gates = circuit["gates"]
    free = {i for i, g in enumerate(gates) if g["op"] == "input"}
    uses = Counter(tuple(mac["weight"]) for mac in circuit["macs"])
    require(uses, "no weight uses")
    require(
        all(w and all(type(i) is int and 0 <= i < len(gates) for i in w) for w in uses),
        "invalid weight",
    )
    rows = []
    for ids in blocks:
        ids = list(ids)
        require(
            all(type(i) is int and 0 <= i < len(gates) and i not in free for i in ids),
            "invalid computed gate",
        )
        inside = set(ids)
        incoming = {j for i in inside for j in gates[i]["sources"]} - inside - free
        covered = [w for w in uses if all(i in free or i in inside for i in w)]
        rows.append((len(inside), len(incoming), covered))
    return uses, rows


def upper_bound(measurement, c, beta):
    """One budget. Recover a rational dual cover and pay for residual uses exactly."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    uses, rows = measurement
    beta = Fraction(beta)
    require(type(c) is int and c >= 0 and beta > 0, "invalid budget or hardness")
    index = {w: i for i, w in enumerate(uses)}
    caps = []
    entries = []
    for gates, bits, words in rows:
        if gates <= c and bits // beta < len(words):
            entries.extend((len(caps), index[w]) for w in words)
            caps.append(bits // beta)
    if not caps:
        return Fraction(1)
    matrix = coo_matrix(
        ([1] * len(entries), tuple(zip(*entries))), shape=(len(caps), len(uses))
    )
    lp = linprog(
        [-u for u in uses.values()],
        A_ub=matrix,
        b_ub=caps,
        bounds=(0, 1),
        method="highs",
    )
    require(lp.success, "cover optimization failed")
    prices = [
        max(0, Fraction(float(-v)).limit_denominator(100000))
        for v in lp.ineqlin.marginals
    ]
    residual = list(uses.values())
    for row, col in entries:
        residual[col] -= prices[row]
    cost = sum(v * b for v, b in zip(prices, caps)) + sum(max(0, r) for r in residual)
    return min(Fraction(1), Fraction(cost, uses.total()))
