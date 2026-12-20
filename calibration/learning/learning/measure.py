"""Exhaustive subset costs on a finite task domain, with rational LP checks."""

import json
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np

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


def probe(r, design, c, saved=None):
    require(c in (0, 1), "only c=0,1 are exact")
    cases = r["trials"][design]
    free, missing = columns(r, cases)
    freq = Counter(m[2] for m in r["macs"])
    wires = sorted(missing)
    uses = [freq[w] for w in wires]
    n = len(r["macs"])
    require(n > 0 and n % 2 == 0, "equal halves require a positive even FMA count")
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
    beta, dual, value = price(k, uses, saved)
    best = {}
    for threshold in (1, 3):
        feasible = [True] * len(k)
        for j in masks:
            feasible[j] = k[j] >= threshold * j.bit_count() and all(
                feasible[j ^ (1 << i)] for i in range(len(wires)) if j >> i & 1
            )
        best[threshold] = max((j for j in masks if feasible[j]), key=work.__getitem__)
    ninety = min(
        (j for j in masks if 10 * (n - sum(uses) + work[j]) >= 9 * n), key=k.__getitem__
    )
    half = min(k[j] for j in masks if 2 * (n - sum(uses) + work[j]) >= n)
    peak, split = halves(work, k, n)
    ratio = max(e["ratio"] for e in cases)
    cert = {
        "wires": wires,
        "uses": uses,
        "k": k,
        "gate": recipes,
        "beta": beta,
        "dual": dual,
        "thresholds": best,
        "ninety": ninety,
        "split": split,
    }
    row = {
        "circuit": r["id"],
        "design": design,
        "d": r["d"],
        "updates": r["n"],
        "lr": r["lr"],
        "gates": r["boolean"],
        "ands": r["ands"],
        "fmas": n,
        "mac_gates": n * r["fma_gates"],
        "worst_ratio": ratio,
        "mean_ratio": np.mean([e["ratio"] for e in cases]),
        "c": c,
        "phi1": str(value * r["fma_gates"]),
        "phi1_per_gate": float(value / n),
        "phi2_b1": work[best[1]] / n,
        "phi2_b3": work[best[3]] / n,
        "phi3_half": half,
        "phi3_90": k[ninety],
        "phi3_all": k[-1],
        "phi4_halves": peak,
    }
    if saved is not None:
        require(json.loads(json.dumps(cert)) == saved, "invalid subset witness")
    return row, cert
