"""Exhaustive subset costs on a finite task domain, with rational LP checks."""

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from . import require


def columns(r, cases):
    wires = r["free"] + r["weights"]
    signals = {
        w: tuple(
            sum(((e["words"][i] >> b) & 1) << j for j, e in enumerate(cases))
            for b in range(32)
        )
        for i, w in enumerate(wires)
    }
    free = {0, (1 << len(cases)) - 1}
    for w in r["free"]:
        free.update(signals[w])
    missing = {w: set(signals[w]) - free for w in r["weights"]}
    return free, {w: v for w, v in missing.items() if v}


def decoder(free, need, c):
    # A one-gate saving leaves exactly the other missing columns on advice wires.
    if c:
        for a, b in product(sorted(free | need), repeat=2):
            for op, z in (("and", a & b), ("xor", a ^ b)):
                if z in need and z not in (a, b):
                    return [op, a, b, z]
    return []


def price(k, uses, saved=None):
    """Solve once. Any primal/dual pair with the same value proves optimality."""
    if not uses:
        return [], [], 0
    masks = range(len(k))
    if saved is None:
        import numpy as np
        from scipy.optimize import linprog

        A = np.array([[(j >> i) & 1 for i in range(len(uses))] for j in masks])
        lp = linprog(-np.array(uses), A_ub=A, b_ub=k, method="highs")
        require(lp.success, "additive price optimization failed")
        beta = [Fraction(float(x)).limit_denominator(100000) for x in lp.x]
        dual = {
            i: Fraction(float(-v)).limit_denominator(100000)
            for i, v in enumerate(lp.ineqlin.marginals)
            if v < -1e-9
        }
    else:
        beta = list(map(Fraction, saved["beta"]))
        dual = {int(i): Fraction(v) for i, v in saved["dual"].items()}
    require(len(beta) == len(uses) and min(beta) >= 0, "invalid charges")
    require(
        all(sum(x for i, x in enumerate(beta) if j >> i & 1) <= k[j] for j in masks),
        "infeasible charges",
    )
    require(all(j in masks and v >= 0 for j, v in dual.items()), "invalid dual")
    require(
        all(
            sum(v for j, v in dual.items() if j >> i & 1) >= u
            for i, u in enumerate(uses)
        ),
        "dual does not cover uses",
    )
    score = sum(a * b for a, b in zip(beta, uses))
    require(score == sum(k[j] * v for j, v in dual.items()), "dual gap")
    return list(map(str, beta)), {j: str(v) for j, v in dual.items()}, score


def halves(work, k, n):
    """Balance uses. At most one word must be shared between halves.

    Keep exclusive words on their sides. Place all shared words consecutively
    across the remaining capacity, then fill with free uses. Only the word
    crossing the midpoint can be shared, and dropping words cannot raise K.
    """
    full = len(work) - 1

    def choices():
        for a, mass in enumerate(work):
            if mass > n // 2:
                continue
            b = full ^ a
            if work[b] <= n // 2:
                yield max(k[a], k[b]), a, b
            elif mass < n // 2:
                for i in range(full.bit_length()):
                    bit = 1 << i
                    if b & bit and work[b ^ bit] <= n // 2:
                        yield max(k[a | bit], k[b]), a | bit, b

    peak, a, b = min(choices())
    return peak, a if a & b == 0 else [a, b]


@dataclass
class Subsets:
    """Arrays indexed by a mask of nonfree weight wires."""

    uses: list[int]
    work: list[int]
    k: list[int]
    total: int
    gate_cost: int


def phi1(s, saved):
    beta, dual, value = price(s.k, s.uses, saved)
    return {
        "phi1": str(value * s.gate_cost),
        "phi1_per_gate": float(value / s.total),
    }, {"beta": beta, "dual": dual}


def phi2(s, saved):
    best = {}
    for threshold in (1, 3):
        feasible = [True] * len(s.k)
        for j, cost in enumerate(s.k):
            feasible[j] = cost >= threshold * j.bit_count() and all(
                feasible[j ^ (1 << i)] for i in range(len(s.uses)) if j >> i & 1
            )
        best[threshold] = max(
            (j for j, ok in enumerate(feasible) if ok), key=s.work.__getitem__
        )
    return {f"phi2_b{t}": s.work[j] / s.total for t, j in best.items()}, {
        "thresholds": best
    }


def phi3(s, saved):
    free = s.total - sum(s.uses)

    def cheapest(percent):
        eligible = (
            j
            for j, mass in enumerate(s.work)
            if 100 * (free + mass) >= percent * s.total
        )
        return min(eligible, key=s.k.__getitem__)

    ninety = cheapest(90)
    return {
        "phi3_half": s.k[cheapest(50)],
        "phi3_90": s.k[ninety],
        "phi3_all": s.k[-1],
    }, {"ninety": ninety}


def phi4(s, saved):
    require(s.total % 2 == 0, "equal halves require an even FMA count")
    peak, split = halves(s.work, s.k, s.total)
    return {"phi4_halves": peak}, {"split": split}


MEASURES = {"phi1": phi1, "phi2": phi2, "phi3": phi3, "phi4": phi4}


def probe(r, design, c, saved=None, *, measures=MEASURES):
    """Compute joint costs once. Each selected measure reads the same subsets."""
    require(c in (0, 1), "only c=0,1 are exact")
    cases = r["trials"][design]
    free, missing = columns(r, cases)
    freq = Counter(m[2] for m in r["macs"])
    wires = sorted(missing)
    uses = [freq[w] for w in wires]
    n = len(r["macs"])
    require(n > 0, "expected at least one FMA")
    require(len(wires) <= 14, "exact enumeration limited to 14 nonfree words")
    masks = range(1 << len(wires))
    work = []
    k = []
    recipes = []
    for mask in masks:
        chosen = [w for i, w in enumerate(wires) if mask >> i & 1]
        need = set().union(*(missing[w] for w in chosen))
        gate = decoder(free, need, c)
        work.append(sum(freq[w] for w in chosen))
        k.append(len(need) - bool(gate))
        recipes.append(gate)
    subsets = Subsets(uses, work, k, n, r["fma_gates"])
    cert = {"wires": wires, "uses": uses, "k": k, "gate": recipes}
    row = {}
    # Early captures saved all four certificates even with filtered CSV columns.
    full = (
        saved is not None
        and {"beta", "dual", "thresholds", "ninety", "split"} <= saved.keys()
    )
    for name, score in MEASURES.items():
        if full or name in measures:
            values, evidence = score(subsets, saved)
            if name in measures:
                row.update(values)
            cert.update(evidence)
    if saved is not None:
        require(json.loads(json.dumps(cert)) == saved, "invalid subset witness")
    return row, cert
