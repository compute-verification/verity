"""The cost of the epoch's boundaries read on the requests they stop, from switched lifetimes (`switched.py`) whose
passes are sent at fixed offsets (the serving cost benchmark's ``--arrivals-from``). Every such pass sends the same
requests at the same offsets, so a request has a latency in every pass of its lifetime, and what a boundary costs is
what the requests it stopped took over what they take where none stopped them.

**The estimate.** A boundary *stops* a request in flight during its stop: from the boundary's time for its cost, both
the epoch's own record's (`serve_tax.record_of`). Over a lifetime's cells (a pass's request) that no boundary stopped,
log latency is fitted as a level for each request plus a level for each pass. A stopped cell's excess is its latency
less what the fit expects of it, and a boundary's cost is the excess of the requests it stopped, a request several
boundaries stopped shared between them. The cost is the boundaries' sum over what the fit expects of the passes with
the epoch on, with Student's t 95% interval over boundaries. A pass's level takes with it whatever moved the whole
pass (the host, a lifetime's drift), which a pass's own seconds can't tell from the epoch (`switched.py`'s whole
effect).

**Its noise floor** is the same estimate where no boundary fell: each pass with the epoch off, and each of stock's, is
given the boundaries of a pass with it on at their offsets from the pass's first request, and the requests in flight
there are kept out of the fit as the stopped ones are. A request is in flight by its own latency, so a slow one is
the likelier counted at either: the noise floor holds what that adds.

**What it leaves out** is what the epoch costs a request no boundary stopped. ``between`` is that as these passes
give it: the passes' levels with the epoch on over off (`switched.fit` on the levels, with the side after the switch
taken off where stock was split alike), exposed to a lifetime's drift as the whole effect is, and holding what a late
answer moves in the requests after it. The epoch's own record of it is its recorder's seconds (`switched.record`).
"""
from __future__ import annotations

import math

import switched as W

#: the seconds by which two passes' offsets of one request may differ and the passes still be one schedule
SAME_OFFSET_S = 0.5
#: the fit's rounds at most, and the change in a level under which it has settled
ROUNDS, SETTLED = 1000, 1e-12

Mark = tuple[float, float]


def lives(arm: dict, load: str) -> dict[str, list[dict]]:
    """An arm's counted passes of ``load`` that kept their requests (`serve_tax.sent_requests`), by lifetime, in the
    order served."""
    out: dict[str, list[dict]] = {}
    for _, r in W.reps_of(arm, load):
        if r.get("requests"):
            out.setdefault(str(r.get("lifetime") or 1), []).append(r)
    return {k: sorted(v, key=lambda r: r.get("pass", r["rep"])) for k, v in out.items()}


def boundaries(arm: dict) -> dict[str, list[Mark]]:
    """Each lifetime's boundaries before its switch, each its time and its stop's seconds, from the record its switch
    kept; a lifetime whose record has no times is left out."""
    switches = arm.get("switches") or ({"1": arm["switch"]} if arm.get("switch") else {})
    out = {}
    for life, s in switches.items():
        rec = (s or {}).get("record") or {}
        if "at" in rec:
            out[life] = [(t, c or 0.0) for t, c in zip(rec["at"], rec["costs_s"])]
    return out


def first(p: dict) -> float:
    return min(p["requests"]["start"])


def in_flight(p: dict, marks: list[Mark]) -> list[list[int]]:
    """For each request of the pass, the marks (by index) during whose stop it was in flight."""
    q = p["requests"]
    return [[k for k, (t, c) in enumerate(marks) if s <= t + c and s + x >= t] for s, x in zip(q["start"], q["latency"])]


def levels(y: list[list[float]], clear: list[list[bool]]) -> tuple[list[float | None], list[float | None]]:
    """Least squares of ``y[p][i]`` over its clear cells on a level for each request ``i`` and one for each pass ``p``,
    by alternating means; None for a request or a pass with no clear cell."""
    n, m = len(y), len(y[0])
    rows = [[i for i in range(m) if clear[p][i]] for p in range(n)]
    cols = [[p for p in range(n) if clear[p][i]] for i in range(m)]
    a, b = [0.0] * m, [0.0] * n
    for _ in range(ROUNDS):
        na = [sum(y[p][i] - b[p] for p in cols[i]) / len(cols[i]) if cols[i] else 0.0 for i in range(m)]
        nb = [sum(y[p][i] - na[i] for i in rows[p]) / len(rows[p]) if rows[p] else 0.0 for p in range(n)]
        moved = max(abs(u - v) for u, v in zip(na + nb, a + b))
        a, b = na, nb
        if moved < SETTLED:
            break
    return [x if cols[i] else None for i, x in enumerate(a)], [x if rows[p] else None for p, x in enumerate(b)]


def share(costs: list[float], over: float) -> dict:
    """Boundaries' ``costs`` summed over ``over`` seconds, with Student's t 95% interval over the boundaries (their
    costs independent, their sum ``n`` times their mean)."""
    n, total = len(costs), sum(costs)
    out = {"boundaries": n, "cost_s": total, "value": total / over if over else None, "ci95": None}
    if n > 1 and over:
        mean = total / n
        half = W.t95(n - 1) * math.sqrt(sum((c - mean) ** 2 for c in costs) / (n - 1)) * math.sqrt(n)
        out["ci95"] = [(total - half) / over, (total + half) / over]
    return out


def read(passes: list[dict], marks: list[list[Mark]]) -> dict | None:
    """One lifetime's passes, each with the marks given it: each mark's cost and the requests in flight at it, what the
    fit expects of each pass, and each pass's level. None where the passes are not one schedule."""
    q0 = passes[0]["requests"]
    offsets = [s - first(passes[0]) for s in q0["start"]]
    for p in passes:
        mine = [s - first(p) for s in p["requests"]["start"]]
        if len(mine) != len(offsets) or max(abs(u - v) for u, v in zip(mine, offsets)) > SAME_OFFSET_S:
            return None
    hit = [in_flight(p, m) for p, m in zip(passes, marks)]
    y = [[math.log(x) for x in p["requests"]["latency"]] for p in passes]
    a, b = levels(y, [[not ks for ks in row] for row in hit])
    out = []
    for p, m, row, level in zip(passes, marks, hit, b):
        if level is None:
            out.append({"level": None, "expected_s": None, "marks": None})
            continue
        costs, n = [0.0] * len(m), [0] * len(m)
        for i, ks in enumerate(row):
            if ks and a[i] is not None:
                for k in ks:
                    costs[k] += (p["requests"]["latency"][i] - math.exp(a[i] + level)) / len(ks)
                    n[k] += 1
        out.append({"level": level, "expected_s": sum(math.exp(x + level) for x in a if x is not None),
                    "marks": [{"cost_s": c, "stopped": k, "stop_s": stop} for c, k, (_, stop) in zip(costs, n, m)]})
    return {"passes": out}


def pooled(units: list[dict]) -> dict:
    """Passes' marks as one share: their costs over what the fit expects of those passes."""
    marks = [x for u in units for x in u["marks"]]
    out = share([x["cost_s"] for x in marks], sum(u["expected_s"] for u in units))
    return out | {"stopped": sum(x["stopped"] for x in marks), "stop_s": sum(x["stop_s"] * x["stopped"] for x in marks)}


def estimate(stock: dict, ours: dict, load: str) -> dict | None:
    """The module's estimate over the lifetimes of ``ours`` whose passes kept their requests and whose switch kept its
    boundaries' times, with stock's passes for the noise floor; None where no lifetime has both, and ``refused`` where
    a lifetime's passes are not one schedule."""
    mine, marks = lives(ours, load), boundaries(ours)
    held = sorted(set(mine) & set(marks), key=int)
    if not held:
        return None
    given, on_of = {}, {}
    for life in held:
        for p in mine[life]:
            if not p.get("switched"):
                end = max(s + x for s, x in zip(p["requests"]["start"], p["requests"]["latency"]))
                on_of[life, p["rep"]] = [(t, c) for t, c in marks[life] if first(p) - 1.0 <= t <= end]
    pool = [[(t - first(p), c) for t, c in on_of[life, p["rep"]]] for life in held for p in mine[life]
            if on_of.get((life, p["rep"]))]
    sides = [("ours", life, mine[life]) for life in held] + [("stock", life, ps) for life, ps in lives(stock, load).items()]
    j = 0
    for side, life, passes in sides:
        for p in passes:
            if side == "ours" and not p.get("switched"):
                given[side, life, p["rep"]] = on_of[life, p["rep"]]
            else:
                given[side, life, p["rep"]] = [(first(p) + o, c) for o, c in pool[j % len(pool)]] if pool else []
                j += 1
    real, placebo, rows, unread = [], [], [], 0
    for side, life, passes in sides:
        got = read(passes, [given[side, life, p["rep"]] for p in passes])
        if got is None:
            return {"refused": f"the passes of {side}'s lifetime {life} do not send their requests at the same offsets"}
        for p, u in zip(passes, got["passes"]):
            on = side == "ours" and not p.get("switched")
            if u["level"] is None:
                unread += 1
                continue
            (real if on else placebo).append(u)
            rows.append({"lifetime": f"{side}.{life}", "side": side, "switched": p.get("switched"),
                         "level": math.exp(u["level"])})
    split = any({bool(r["switched"]) for r in rows if r["lifetime"] == life} == {False, True}
                for life in {r["lifetime"] for r in rows if r["side"] == "stock"})
    rows = [r for r in rows if r["side"] == "ours" or split]
    f = W.fit(rows, split, False, y="level") if rows else None
    between = None
    if f:
        between = {"value": math.expm1(f["on"][0]), "ci95": W.interval(*f["on"], f["df"]), "residual_sd": f["sd"],
                   "df": f["df"], "noise_floor": None}
        if split:
            between["noise_floor"] = {"value": math.expm1(f["after"][0]), "ci95": W.interval(*f["after"], f["df"])}
    return {"boundaries": pooled(real), "placebo": pooled(placebo) if pool else None, "between": between,
            "passes": {"on": len(real), "elsewhere": len(placebo)}, "unread": unread}


def text(e: dict | None, ours: str) -> list[str]:
    """The estimate in words, under `switched.text`'s lines."""
    if not e:
        return []
    head = "  at its boundaries, read on the requests they stopped: "
    if "refused" in e:
        return [f"{head}not read ({e['refused']})"]
    b, placebo, lines = e["boundaries"], e["placebo"], []
    n = b["boundaries"]
    if not n:
        lines.append(f"{head}no boundary in the passes of {ours} read")
    else:
        floor = (f"the same where no boundary fell, {placebo['boundaries']} times: {W.pct(placebo['value'])}"
                 f"{W.ends(placebo)}" if placebo and placebo["boundaries"] else "no pass without one to read the same on")
        lines.append(f"{head}{W.pct(b['value'])}{W.ends(b)} of the requests' seconds with the epoch on; {n} boundaries, "
                     f"one stopping {b['stopped'] / n:.1f} requests and costing them {b['cost_s'] / n:.2f} s, "
                     f"{b['stop_s'] / n:.2f} s of it the stop its record holds; {floor}")
    m = e["between"]
    if m:
        floor = m["noise_floor"]
        lines.append(f"  between its boundaries, the passes' levels with the epoch on over off: {W.pct(m['value'])}"
                     f"{W.ends(m)}, residual {100 * m['residual_sd']:.2f}% a pass; "
                     + (f"stock's side after its switch over before it, taken off: {W.pct(floor['value'])}{W.ends(floor)}"
                        if floor else "a lifetime's drift assumed nil"))
    if e["unread"]:
        lines.append(f"  {e['unread']} passes left out: a boundary stopped every request of theirs")
    return lines
