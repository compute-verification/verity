"""The cost of ours over stock from server lifetimes switched inside (the serving cost benchmark's ``--switch-after``):
ours serves its first passes with its epoch on and the rest with it closed, on the same engine, so the cost is read
inside a lifetime and the spread between lifetimes and their startups leave it.

**The estimate.** A pass's seconds (from its users' first send to the last one's last answer, as the benchmark's cost
counts them; sent at fixed offsets, which fix that span, its requests' latencies summed) on a log scale are fitted,
over every counted pass of both arms, by least squares on: a level for each server lifetime; the epoch on (a pass of
ours before its switch), whose coefficient d is the cost, exp(d) - 1 of serving time; and with a lifetime of stock
switched alike, the side after the switch (``after``), common to both arms, so that a lifetime's drift between its two
sides is stock's and d is the difference in differences. The interval is Student's t at the fit's residual degrees of
freedom. This is the whole effect: the same requests' serving time with the epoch on over off, whatever the epoch does
on the way, the batches its boundaries reshape included. A design is named by what it serves: ``on then off`` (ours's
lifetimes alone switched, whose cost is over ours after its switch and against stock only where nothing carries over)
or ``on then off, stock split alike``.

Beside it, in no verdict: ``at_equal_steps``, the same fit with the log of the pass's engine steps (vLLM's own
counters, `serve_tax.SCHEDULE`) added, which is the cost at equal engine steps and the whole effect only where the
epoch moves no step; and ``steps``, the epoch's effect on a pass's engine steps under the same fit. A boundary stops
and resumes every running request, so the steps the same requests take are the epoch's to move.

And ``record`` (`cost`'s): the epoch's own record of its passes on, each lifetime's as the benchmark kept it at the
switch (`serve_tax.record_of`): its boundaries' costs and its records' seconds on the engine's thread over those
passes' serving seconds, with an interval over boundaries. Beside the whole effect it says how much of it the record
accounts for; the rest is what the record does not see.

**What it rests on**, each beside the estimate where the passes can test it:

- *no carry-over*: what the epoch did while on changes nothing after it is closed, so ours's passes after the switch
  are its parent's. ``carry_over`` is ours's side after the switch over stock's, each lifetime's mean of its log
  seconds, with its t interval over lifetimes (stock's side after the switch where its lifetimes were switched, else
  all of them); ``preemptions`` counts the requests ours preempted on each side (the epoch's cuts preempt the requests
  running at a boundary, so the side after the switch has none where the epoch is off).
- *no drift* (``on then off`` alone): a lifetime's later passes serve as fast as its earlier ones. With stock split
  alike it is not assumed: ``noise_floor`` is stock's side after the switch over its side before it, which the
  difference in differences takes off.

The verdict is the benchmark's, on the whole effect: under the target where the interval's upper end is at or under
it, over where its lower end is over it, else not shown; ``resolved`` says whether the interval's half-width is at
most half the target, the width at which a cost at half the target shows under it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

ON_OFF, SPLIT = "on then off", "on then off, stock split alike"
UNDER, OVER, NOT_SHOWN = "under", "over", "not shown"
#: Student's t at 0.975 for 1 to 9 degrees of freedom; past them the Cornish-Fisher series (`t95`)
T95_SMALL = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262)
Z975 = 1.959963984540054


def t95(df: int) -> float:
    """Student's t quantile at 0.975 for ``df`` degrees of freedom, to three decimals."""
    if df < 1:
        raise ValueError("no degrees of freedom")
    if df <= len(T95_SMALL):
        return T95_SMALL[df - 1]
    z, n = Z975, float(df)
    return (z + (z**3 + z) / (4 * n) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * n**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * n**3)
            + (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / (92160 * n**4))


def solve(a: list[list[float]]) -> list[list[float]] | None:
    """The inverse of the square matrix ``a`` by Gauss-Jordan elimination; None where it is singular."""
    n = len(a)
    m = [row[:] + [float(i == j) for j in range(n)] for i, row in enumerate(a)]
    scale = max((abs(x) for row in a for x in row), default=1.0) or 1.0
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) <= 1e-12 * scale:
            return None
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        m[c] = [x / piv for x in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [row[n:] for row in m]


def ols(x: Sequence[Sequence[float]], y: Sequence[float]) -> dict | None:
    """Least squares of ``y`` on the columns of ``x`` (a row a pass): the coefficients, their standard errors, the
    residuals' standard deviation and degrees of freedom. None where the columns are not independent or no degree of
    freedom is left."""
    k, n = len(x[0]), len(y)
    xtx = [[sum(r[i] * r[j] for r in x) for j in range(k)] for i in range(k)]
    inv = solve(xtx)
    if inv is None or n <= k:
        return None
    xty = [sum(r[i] * v for r, v in zip(x, y)) for i in range(k)]
    b = [sum(inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
    res = [v - sum(bi * ri for bi, ri in zip(b, r)) for r, v in zip(x, y)]
    df = n - k
    s2 = sum(e * e for e in res) / df
    return {"b": b, "se": [math.sqrt(max(s2 * inv[i][i], 0.0)) for i in range(k)], "sd": math.sqrt(s2), "df": df}


def interval(d: float, se: float, df: int) -> list[float]:
    """A log-scale coefficient's 95% interval as fractions of the reference: exp(d -+ t se) - 1."""
    h = t95(df) * se
    return [math.expm1(d - h), math.expm1(d + h)]


def reps_of(arm: dict, load: str) -> list[tuple[str, dict]]:
    """An arm's counted passes of ``load``, by either client's name for them (vLLM's names a pass by its load and
    rung), each with its pass's name."""
    return [(name, r) for name, reps in arm["loads"].items() if load in (name, name.rpartition("@")[0]) for r in reps]


def passes(stock: dict, ours: dict, load: str) -> list[dict]:
    """Each counted pass of ``load`` of either arm (`serve_tax.lifetimes`'s reps, the warm-up left out), with its arm's
    side, lifetime, whether it was served after its lifetime's switch, its seconds, engine steps and preemptions."""
    out = []
    for side, arm in (("stock", stock), ("ours", ours)):
        for name, r in reps_of(arm, load):
            out.append({"side": side, "name": name, "lifetime": f"{side}.{r.get('lifetime') or 1}",
                        "pass": r.get("pass", r["rep"]),
                        "switched": r.get("switched"), "seconds": r.get("requests_s") or r.get("span_s"),
                        "steps": r.get("steps"),
                        "preemptions": r.get("preemptions"), "sent": r.get("sent"), "ok": r.get("ok"),
                        "output_tokens": r.get("output_tokens")})
    return out


def switched(arm: dict, load: str) -> bool:
    """Whether any counted pass of ``arm`` on ``load`` was served under ``--switch-after``."""
    return any(r.get("switched") is not None for _, r in reps_of(arm, load))


def fit(rows: list[dict], split: bool, steps: bool, y: str = "seconds") -> dict | None:
    """The fit of the module's docstring over ``rows``: the coefficients of the epoch on (``on``), the side after the
    switch where ``split`` (``after``), and log steps where ``steps`` (``slope``)."""
    lives = sorted({r["lifetime"] for r in rows})
    x = []
    for r in rows:
        on = float(r["side"] == "ours" and not r["switched"])
        x.append([float(r["lifetime"] == life) for life in lives] + [on] + ([float(bool(r["switched"]))] if split else [])
                 + ([math.log(r["steps"])] if steps else []))
    f = ols(x, [math.log(r[y]) for r in rows])
    if f is None:
        return None
    k = len(lives)
    names = ["on"] + (["after"] if split else []) + (["slope"] if steps else [])
    return {"df": f["df"], "sd": f["sd"], **{n: (f["b"][k + i], f["se"][k + i]) for i, n in enumerate(names)}}


def verdict(ci: list[float] | None, target: float) -> str:
    """The benchmark's words for an interval of fractions against ``target`` percent."""
    if ci is None:
        return NOT_SHOWN
    return UNDER if ci[1] <= target / 100 else OVER if ci[0] > target / 100 else NOT_SHOWN


def carry_over(rows: list[dict], split: bool) -> dict | None:
    """Ours's side after the switch over stock's (stock's side after the switch where ``split``, else all of its
    passes), each lifetime's mean log seconds, with a t interval over lifetimes.
    None where the lifetimes leave no degree of freedom."""
    means: dict[str, list[float]] = {}
    for r in rows:
        if (r["side"] == "ours" and r["switched"]) or (r["side"] == "stock" and (r["switched"] or not split)):
            means.setdefault(r["lifetime"], []).append(math.log(r["seconds"]))
    o = [sum(v) / len(v) for k, v in means.items() if k.startswith("ours.")]
    s = [sum(v) / len(v) for k, v in means.items() if k.startswith("stock.")]
    df = len(o) + len(s) - 2
    if not o or not s or df < 1:
        return None
    mo, ms = sum(o) / len(o), sum(s) / len(s)
    sp = math.sqrt((sum((v - mo) ** 2 for v in o) + sum((v - ms) ** 2 for v in s)) / df)
    se = sp * math.sqrt(1 / len(o) + 1 / len(s))
    return {"value": math.expm1(mo - ms), "ci95": interval(mo - ms, se, df), "lifetimes": {"ours": len(o), "stock": len(s)}}


def estimate(rows: list[dict], target: float) -> dict:
    """The cost of ours over stock from switched lifetimes' passes (`passes`), as the module's docstring says, against
    ``target`` percent; ``measured`` False with ``why`` where the passes can't give it."""
    rows = [r for r in rows if r["seconds"]]
    split_of = {}
    for r in rows:
        split_of.setdefault(r["lifetime"], set()).add(bool(r["switched"]))
    both = {k for k, v in split_of.items() if v == {False, True}}
    ours_split = sorted(k for k in both if k.startswith("ours."))
    stock_split = sorted(k for k in both if k.startswith("stock."))
    if not ours_split:
        return {"measured": False, "why": "no lifetime of ours served counted passes on both sides of its switch"}
    if any(r["side"] == "ours" and r["switched"] is None for r in rows):
        return {"measured": False, "why": "a lifetime of ours was served with no switch, and one switched beside it"}
    if len({r["name"] for r in rows}) > 1:
        return {"measured": False, "why": f"the passes of load {sorted({r['name'] for r in rows})} are at more than one "
                                          "rung: a cost is of one"}
    if any(r["ok"] != r["sent"] for r in rows) or len({r["output_tokens"] for r in rows}) > 1:
        return {"measured": False, "why": "the passes did not do the same work (a request unserved, or another count of "
                                          "output tokens)"}
    split = bool(stock_split)
    rows = [r for r in rows if r["side"] == "stock" or r["lifetime"] in ours_split]
    f = fit(rows, split, False)
    if f is None:
        return {"measured": False, "why": "the passes leave the fit no degree of freedom"}
    d, se = f["on"]
    ci = interval(d, se, f["df"])
    half = (ci[1] - ci[0]) / 2
    held = moved = None
    if all(r["steps"] for r in rows):
        h = fit(rows, split, True)
        if h:
            hci = interval(*h["on"], h["df"])
            held = {"value": math.expm1(h["on"][0]), "ci95": hci, "half_width": (hci[1] - hci[0]) / 2,
                    "slope": h["slope"], "residual_sd": h["sd"], "df": h["df"]}
        s = fit([r | {"seconds": r["steps"]} for r in rows], split, False)
        if s:
            moved = {"value": math.expm1(s["on"][0]), "ci95": interval(*s["on"], s["df"])}
            moved["moved"] = not moved["ci95"][0] <= 0 <= moved["ci95"][1]
    floor = None
    if split:
        a, ase = f["after"]
        floor = {"arm": "stock", "over": "a lifetime's side after its switch over its side before it",
                 "value": math.expm1(a), "ci95": interval(a, ase, f["df"]), "lifetimes": len(stock_split)}
        floor["leaves_out_zero"] = not floor["ci95"][0] <= 0 <= floor["ci95"][1]
    ours = [r for r in rows if r["side"] == "ours"]
    counts = {k: sum(r["preemptions"] or 0 for r in ours if bool(r["switched"]) == after)
              for k, after in (("on", False), ("off", True))}
    return {"measured": True, "design": SPLIT if split else ON_OFF, "value": math.expm1(d), "ci95": ci,
            "half_width": half, "resolved": half <= target / 200, "verdict": verdict(ci, target), "target": target,
            "noise_floor": floor, "residual_sd": f["sd"], "df": f["df"], "at_equal_steps": held, "steps": moved,
            "carry_over": carry_over(rows, split), "preemptions": counts,
            "passes": {"ours_on": sum(not r["switched"] for r in ours), "ours_off": sum(bool(r["switched"]) for r in ours),
                       "stock": len(rows) - len(ours)},
            "lifetimes": {"ours": len(ours_split), "stock": len({r["lifetime"] for r in rows if r["side"] == "stock"}),
                          "stock_split": len(stock_split)}}


def record(arm: dict) -> dict | None:
    """The epoch's own record of its passes before the switch, over the arm's lifetimes (`serve_tax.record_of`, each
    lifetime's): its boundaries' costs and its recorder's seconds on the engine's thread over those passes' serving
    seconds, with Student's t 95% interval over every boundary (with no boundary in the passes, the recorder's alone).
    None where no lifetime kept one."""
    switches = arm.get("switches") or ({"1": arm["switch"]} if arm.get("switch") else {})
    kept = [x["record"] for x in switches.values() if x and x.get("record")]
    if not kept:
        return None
    if refused := [r["refused"] for r in kept if "refused" in r]:
        return {"refused": refused[0]}
    costs = [c for r in kept for c in r["costs_s"]]
    recorder = None if any(r["recorder_s"] is None for r in kept) else sum(r["recorder_s"] for r in kept)
    serving = sum(r["serving_s"] for r in kept)
    out = {"lifetimes": len(kept), "boundaries": len(costs), "cost_s": None, "recorder_s": recorder,
           "serving_s": serving, "share": None, "ci95": None}
    if None in costs or recorder is None or not serving:
        return out
    total = sum(costs)
    out |= {"cost_s": total, "share": (total + recorder) / serving}
    if len(costs) > 1:
        mean = total / len(costs)
        sd = math.sqrt(sum((c - mean) ** 2 for c in costs) / (len(costs) - 1))
        half = t95(len(costs) - 1) * sd * math.sqrt(len(costs))
        out["ci95"] = [(total - half + recorder) / serving, (total + half + recorder) / serving]
    return out


def cost(stock: dict, ours: dict, load: str, target: float) -> dict:
    """The cost line of a job whose lifetimes were switched (prod_repro's ``cost``'s form, its ``switched`` the
    estimate): no metric's point, since no metric is measured this way."""
    e = estimate(passes(stock, ours, load), target)
    if not e["measured"]:
        return e
    e["record"] = record(ours)
    return {"measured": True, "value": e["value"], "verdict": e["verdict"], "target": target,
            "noise_floor": e["noise_floor"], "same_work": True, "stands": False, "metric": None,
            "how": {"by": f"switched lifetimes, {e['design']}: the epoch's coefficient on log seconds, its whole effect "
                          "(switched.py); the cost at equal engine steps beside it, in no verdict"},
            "switched": e}


def pct(x: float) -> str:
    """A fraction as a signed percentage."""
    return f"{100 * x:+.2f}%"


def ends(c: dict | None) -> str:
    """An estimate's 95% interval in brackets, after a space; nothing where it has none."""
    return "" if not c or not c.get("ci95") else f" [{pct(c['ci95'][0])}, {pct(c['ci95'][1])}]"


def text(c: dict, stock: str, ours: str) -> list[str]:
    """The cost line of a switched job, in words."""
    e = c["switched"]
    lives, n = e["lifetimes"], e["passes"]
    said = {UNDER: "yes", OVER: "NO, the lower end of the interval is over it", NOT_SHOWN: "not shown"}[c["verdict"]]
    over = stock if lives["stock"] else "itself after its switch"
    lines = [f"cost: {ours} over {over} {pct(e['value'])} of serving time, its whole effect, 95% interval{ends(e)}, "
             f"half-width {100 * e['half_width']:.2f} points; under {e['target']:g}%: {said}; "
             f"{'resolved' if e['resolved'] else 'NOT resolved'} (half-width at most {e['target'] / 2:g} points)",
             f"  {e['design']}: {lives['ours']} lifetime{'s' * (lives['ours'] != 1)} of {ours}, {n['ours_on']} passes on "
             f"and {n['ours_off']} off; {lives['stock']} of {stock} ({lives['stock_split']} split), {n['stock']} passes; "
             f"{e['df']} degrees of freedom, residual {100 * e['residual_sd']:.2f}% a pass"]
    held = e["at_equal_steps"]
    if held:
        lines.append(f"  at equal engine steps, in no verdict (the whole effect only where the epoch moves no step): "
                     f"{pct(held['value'])}{ends(held)}, at the fitted {held['slope'][0]:.2f} of log steps, residual "
                     f"{100 * held['residual_sd']:.2f}% a pass")
    if e["steps"]:
        lines.append(f"  the epoch's effect on a pass's engine steps: {pct(e['steps']['value'])}{ends(e['steps'])}"
                     + (" -- it MOVED them" if e["steps"]["moved"] else ""))
    floor = e["noise_floor"]
    lines.append("  noise floor, taken off by the difference in differences: " + (
        f"{stock}'s side after its switch over before it {pct(floor['value'])}{ends(floor)}" if floor else
        f"none, no lifetime of {stock} was split, so a lifetime's drift is assumed nil" if lives["stock"] else
        "none, no stock arm was served, so a lifetime's drift is assumed nil"))
    co = e["carry_over"]
    lines.append(f"  carry-over, {ours} after its switch over {stock}: " + (
        f"{pct(co['value'])}{ends(co)} over lifetimes" if co else "not measured, too few lifetimes"))
    p = e["preemptions"]
    lines.append(f"  {ours}'s preemptions: {p['on']:g} with the epoch on, {p['off']:g} off")
    r = e.get("record")
    if r and r.get("share") is not None:
        lines.append(f"  the epoch's own record of its passes on: {pct(r['share'])}{ends(r)} of their serving seconds, "
                     f"{r['boundaries']} boundaries ({r['cost_s']:.2f} s) and its records on the engine's thread "
                     f"({r['recorder_s']:.2f} s); the whole effect less it, which the record does not see: "
                     f"{pct(e['value'] - r['share'])}")
    elif r:
        lines.append(f"  the epoch's own record of its passes on: not read ({r.get('refused') or 'a cost unknown'})")
    return lines
