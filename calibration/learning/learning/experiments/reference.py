"""Panel-specific effective compute with explicit interpolation support."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .. import require
from .frontier import CHECK, RECIPES, VERSION, schedule
from .gain import compute, grade, read


def validate(rows):
    seen = set()
    for r in rows:
        i = r["recipe"]
        key = i, r["seed"]
        require(key not in seen and r["task"] == VERSION, "duplicate or wrong task")
        seen.add(key)
        require(
            (r["width"], r["depth"], r["optimizer"], r["lr"], r["schedule"])
            == RECIPES[i]
            and (r["batch"], r["context"]) == (64, 256),
            "profile changed",
        )
        require(list(map(tuple, r["profile"])) == schedule(i), "grid changed")
        require(
            len(r["scores"]) == len(schedule(i))
            and all(
                len(pair) == 2 and all(math.isfinite(v) for v in pair)
                for pair in r["scores"]
            ),
            "incomplete panels",
        )


def rank(rows):
    validate(rows)
    require(
        sorted(r["recipe"] for r in rows) == list(range(8))
        and {r["seed"] for r in rows} == {12101},
        "incomplete screen",
    )
    return sorted(
        (
            mean(
                y[0]
                for (b, _), y in zip(r["profile"], r["scores"])
                if b in (1536, 2048, 3072, 4096, 6144)
            ),
            r["recipe"],
        )
        for r in rows
    )


def envelope(rows, panel):
    groups = defaultdict(list)
    for r in rows:
        for (u, n), y in zip(r["profile"], r["scores"], strict=True):
            if u not in CHECK:
                groups[u, r["recipe"], compute(r, n)].append(y[panel])
    best = {}
    for (u, i, c), values in groups.items():
        best[u] = min(best.get(u, (math.inf,)), (mean(values), c, i))
    pts = []
    for u, (y, c, i) in sorted(best.items()):
        if not pts or y < pts[-1][1]:
            pts.append((c, y, i))
    return pts


class Curve:
    def __init__(self, pts):
        self.points = pts
        self.x = np.log([p[0] for p in pts])
        self.y = np.array([p[1] for p in pts])
        require(
            len(pts) >= 5 and all(np.diff(self.x) > 0) and all(np.diff(self.y) < 0),
            "need a decreasing reference",
        )
        self.fit = grade.fit([(x, y) for x, y, _ in pts])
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
        fitted = grade.target(self.fit, start, g)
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
    decision = "pass" if lo >= needed else "miss" if hi < needed else "unresolved"
    return {
        "supported": intervals[0][2],
        "minimum_supported": min(i[2] for i in intervals),
        "low": lo,
        "high": hi,
        "decision": decision,
    }


def analyze(rows, observations):
    validate(rows)
    seeds = {r["seed"] for r in rows}
    recipes = {r["recipe"] for r in rows}
    require(
        len(seeds) >= 4
        and 12101 not in seeds
        and len(rows) == len(seeds) * len(recipes),
        "unpaired replication",
    )
    out = {
        "task": VERSION,
        "recipes": sorted(recipes),
        "seeds": sorted(seeds),
        "panels": {},
        "results": [],
    }
    for panel in range(2):
        curves = [
            Curve(envelope([r for r in rows if r["seed"] != drop], panel))
            for drop in [None, *sorted(seeds)]
        ]
        main = curves[0]
        checks = []
        for u in CHECK:
            values = []
            for i in recipes:
                losses = [
                    y[panel]
                    for r in rows
                    if r["recipe"] == i
                    for (budget, n), y in zip(r["profile"], r["scores"])
                    if budget == u
                ]
                values.append(mean(losses))
            x = compute({"width": 256, "depth": 6, "context": 256, "batch": 64}, u)
            checks.append(
                (
                    u,
                    min(values),
                    main.loss(x),
                    main.fit["E"] + main.fit["A"] * x ** (-main.fit["gamma"]),
                )
            )
        out["panels"][panel] = {
            "points": main.points,
            "fit": main.fit,
            "checks": checks,
        }
        groups = defaultdict(dict)
        for r in observations:
            require(
                r["phase"] in ("search", "resolution", "confirm")
                and r["device"] == "rocm"
                and (r["width"], r["depth"], r["context"], r["batch"])
                == (256, 6, 256, 64),
                "incompatible evaluation",
            )
            if int(r["phase"] != "search") != panel:
                continue
            for n, end in zip(r["checkpoints"], r["loss"], strict=True):
                group = groups[r["phase"], r["arm"], r["lr"], n]
                require(r["seed"] not in group, "duplicate observation")
                group[r["seed"]] = (r["bpb"][0], end)
        for key, data in groups.items():
            size = 8 if panel else 4
            require(len(data) == size, "incomplete evaluation")
            for g in (1.1, 1.25, 1.5, 2, 11):
                out["results"].append(
                    dict(
                        phase=key[0],
                        arm=key[1],
                        lr=key[2],
                        step=key[3],
                        gain=g,
                        **assess(curves, list(data.values()), g, size - 1),
                    )
                )
    return out


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("observations", nargs="*")
    a = p.parse_args(argv)
    rows = read(a.reference)
    result = (
        analyze(rows, [r for file in a.observations for r in read(file)])
        if a.observations
        else rank(rows)
    )
    print(json.dumps(result, allow_nan=False))
