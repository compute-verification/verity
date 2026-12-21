"""Compute-equivalent gains on a decreasing empirical frontier. Fit follows slowdown/v2."""

import math

import numpy as np

from . import require

FORM = "L(C) = E + A*C^-gamma"
#: the fit: its points per decade of C, the fewest it takes and the least factor in C they span, the count under which
#: it is provisional, its parameters (on no more points its residuals bound nothing), and the digits E, A and γ keep
PER_DECADE, FIT_MIN, FIT_SPAN, FIT_TARGET, PARAMS, DIGITS = 20, 3, 10.0, 5, 3, 6
#: γ's grid, refined about its best by golden section
GAMMAS = np.linspace(0.01, 2.0, 399)


def _num(v: float, digits: int = DIGITS) -> float:
    return float(f"{v:.{digits}g}")


def fit(points: list[tuple[float, float]]) -> dict | None:
    """L(C) = E + A·C^(−γ) through `points` (C in consistent compute units, loss in bits per byte). It reads their frontier (by C, the loss
    strictly falling), one point per 1/`PER_DECADE` decade of C, and fits by least squares in relative loss: for each γ
    of `GAMMAS` and then by golden section about the best, (E, A) by weighted linear least squares, E held in [0, the
    least loss) and A > 0. E, A and γ are kept to `DIGITS` digits, the values every gain reads, and the residuals are
    theirs. None on fewer than `FIT_MIN` points or a span under `FIT_SPAN`; `provisional` on fewer than `FIT_TARGET`."""
    bins, least = {}, math.inf
    for c, l in sorted(points):
        if l < least:
            least, bins[math.floor(PER_DECADE * math.log10(c))] = l, (c, l)
    pts = sorted(bins.values())
    if len(pts) < FIT_MIN or pts[-1][0] < FIT_SPAN * pts[0][0]:
        return None
    c, l = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    z, w, top = np.log(c / c.max()), 1 / l, l.min() * (1 - 1e-9)

    def solve(g: float) -> tuple[float, float, float, float] | None:
        x = np.exp(-g * z)
        (e, a), *_ = np.linalg.lstsq(
            np.stack([w, x * w], 1), np.ones_like(l), rcond=None
        )
        if not 0 <= e < top:
            e = min(max(float(e), 0.0), top)
            a = float(((l - e) * x * w * w).sum() / (x * x * w * w).sum())
        if a <= 0:
            return None
        r = (e + a * x) * w - 1
        return float(r @ r), g, float(e), float(a)

    tried = [t for g in GAMMAS if (t := solve(float(g)))]
    if not tried:
        return None
    step, phi = float(GAMMAS[1] - GAMMAS[0]), (math.sqrt(5) - 1) / 2
    lo, hi = max(1e-6, min(tried)[1] - step), min(tried)[1] + step
    for _ in range(60):
        m1, m2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
        t1, t2 = solve(m1), solve(m2)
        tried += [t for t in (t1, t2) if t]
        if t2 is None or t1 is not None and t1[0] <= t2[0]:
            hi = m2
        else:
            lo = m1
    _, g, e, a = min(tried)
    out = {
        "form": FORM,
        "E": _num(e),
        "A": _num(a * float(c.max()) ** g),
        "gamma": _num(g),
        "points": len(pts),
        "C_lo": float(c.min()),
        "C_hi": float(c.max()),
        "provisional": len(pts) < FIT_TARGET,
    }
    res = [100 * (y / (out["E"] + out["A"] * x ** -out["gamma"]) - 1) for x, y in pts]
    return out | {"rms_pct": _num(math.sqrt(sum(v * v for v in res) / len(res)), 3)}


def target(f: dict, l0: float, g: float) -> float | None:
    """The loss a gain of `g` from `l0` reaches on the fit, E + (l0 − E)·g^(−γ); None where `l0` is at or below E, which
    no compute reaches."""
    return f["E"] + (l0 - f["E"]) * g ** -f["gamma"] if l0 > f["E"] else None


class Curve:
    def __init__(self, pts):
        self.points = pts
        self.x = np.log([p[0] for p in pts])
        self.y = np.array([p[1] for p in pts])
        require(
            len(pts) >= 5 and all(np.diff(self.x) > 0) and all(np.diff(self.y) < 0),
            "need a decreasing reference",
        )
        self.fit = fit([(x, y) for x, y, _ in pts])
        require(self.fit and not self.fit["provisional"], "insufficient support")

    def cost(self, y):
        if self.y[-1] <= y <= self.y[0]:
            return math.exp(float(np.interp(y, self.y[::-1], self.x[::-1])))

    def loss(self, x):
        if x > 0 and self.x[0] <= math.log(x) <= self.x[-1]:
            return float(np.interp(math.log(x), self.x, self.y))

    def gain(self, start, end):
        a, b = self.cost(start), self.cost(end)
        if a and b:
            return b / a

    def thresholds(self, start, g):
        cost = self.cost(start)
        if cost is None:
            return None
        empirical = self.loss(cost * g)
        fitted = target(self.fit, start, g)
        if empirical is None or fitted is None or self.cost(fitted) is None:
            return None
        return empirical, fitted


def assess(curves, pairs, g, needed):
    """Return an interval for passes, counting missing support as unknown."""
    intervals = []
    for curve in curves:
        bounds = [curve.thresholds(start, g) for start, end in pairs]
        for method in range(2):
            known = [
                end <= t[method] for (_, end), t in zip(pairs, bounds) if t is not None
            ]
            intervals.append(
                (sum(known), sum(known) + len(pairs) - len(known), len(known))
            )
    lo = min(i[0] for i in intervals)
    hi = max(i[1] for i in intervals)
    # The reported range spans estimates. The decision requires every estimate.
    if lo >= needed:
        decision = "pass"
    elif any(upper < needed for _, upper, _ in intervals):
        decision = "miss"
    else:
        decision = "unresolved"
    return {
        "supported": intervals[0][2],
        "minimum_supported": min(i[2] for i in intervals),
        "low": lo,
        "high": hi,
        "decision": decision,
    }
