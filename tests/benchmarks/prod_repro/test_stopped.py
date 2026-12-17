"""The boundaries' cost read on the requests they stopped (stopped.py), on synthetic lifetimes: every pass sends the
same requests at the same offsets, a request's latency is its own level times its pass's level and noise, and a
boundary adds its stop and what follows it to each request in flight at it."""
from __future__ import annotations

import math
import random

import pytest
import stopped as B
import switched as W

LOAD = "agentic@4"
REQUESTS, EVERY, STOP, AFTER = 24, 61.0, 0.5, 0.25
OFFSETS = [8.0 * i for i in range(REQUESTS)]
BASE = [9.0 + 7.0 * ((5 * i) % 11) / 11 for i in range(REQUESTS)]
PASS_S = 260.0


def arm(rng: random.Random, name: str, lifetimes: int, k: int, on: bool, spacing: float | None = EVERY,
        pass_sd: float = 0.004, cell_sd: float = 0.01, drift: float = 0.0, epoch: float = 0.0,
        split: bool = True) -> tuple[dict, float, float]:
    """An arm's metrics as `serve_tax.lifetimes` gives them, ``lifetimes`` lifetimes of ``k`` passes then ``k`` after
    the switch, the epoch on before it where ``on``, with a boundary every ``spacing`` seconds while it is. ``drift``
    slows the passes after the switch and ``epoch`` every request of a pass with the epoch on. With it, the seconds
    its boundaries added and its requests' seconds without them, over the passes with the epoch on."""
    reps, switches, added, plain = [], {}, 0.0, 0.0
    for life in range(1, lifetimes + 1):
        t0 = 1.7e9 + 1e5 * life + (0 if name == "stock" else 5e4)
        marks = [t0 + 20.0 + spacing * j for j in range(int(k * PASS_S / spacing))] if on and spacing else []
        for p in range(1, 2 * k + 1):
            after = p > k
            level = rng.gauss(0.0, pass_sd) + (drift if after else 0.0) + (epoch if on and not after else 0.0)
            starts = [t0 + PASS_S * (p - 1) + o for o in OFFSETS]
            latency = [b * math.exp(level + rng.gauss(0.0, cell_sd)) for b in BASE]
            if on and not after:
                plain += sum(latency)
                for t in marks:
                    for i, s in enumerate(starts):
                        if s <= t + STOP and s + latency[i] >= t:
                            latency[i] += STOP + AFTER
                            added += STOP + AFTER
            reps.append({"rep": (life - 1) * 2 * k + p, "pass": p, "lifetime": life, "switched": after if split else None,
                         "requests": {"start": starts, "latency": latency}})
        if on:
            switches[str(life)] = {"epoch": "closed", "record": {"at": marks, "costs_s": [STOP] * len(marks)}}
    return {"arm": name, "loads": {LOAD: reps}, **({"switches": switches} if on else {})}, added, plain


def test_the_boundaries_cost_is_the_excess_of_the_requests_they_stopped_with_its_noise_floor_at_no_boundary():
    rng = random.Random(3)
    stock, _, _ = arm(rng, "stock", 2, 6, on=False)
    ours, added, plain = arm(rng, "ours", 2, 6, on=True)
    e = B.estimate(stock, ours, LOAD)
    b, placebo, between = e["boundaries"], e["placebo"], e["between"]
    # the boundaries that fell while a pass's requests were in flight, each request they stopped counted once
    assert 30 < b["boundaries"] <= sum(len(s["record"]["at"]) for s in ours["switches"].values())
    assert b["stopped"] == pytest.approx(added / (STOP + AFTER)) and b["stop_s"] == pytest.approx(STOP * b["stopped"])
    assert b["value"] == pytest.approx(added / plain, rel=0.05) and b["ci95"][0] < added / plain < b["ci95"][1]
    assert b["cost_s"] == pytest.approx(added, rel=0.05)
    # where no boundary fell the same reading finds nothing, as tightly; and the requests none stopped cost nothing
    assert placebo["ci95"][0] < 0 < placebo["ci95"][1] and abs(placebo["value"]) < 0.1 * b["value"]
    assert placebo["boundaries"] > b["boundaries"] and e["passes"] == {"on": 12, "elsewhere": 36}
    assert e["unread"] == {"passes": 0, "requests": 0}
    assert between["ci95"][0] < 0 < between["ci95"][1] and between["noise_floor"]["ci95"][0] < 0 < between["noise_floor"]["ci95"][1]


def test_what_moves_a_whole_pass_leaves_the_boundaries_cost_and_is_read_between_them():
    """A lifetime's drift and a cost of the epoch on every request are the passes' levels', where the whole effect of
    the passes' seconds has them with the boundaries'."""
    def read(**how) -> tuple[dict, float]:
        rng = random.Random(5)
        ours, added, plain = arm(rng, "ours", 2, 6, on=True, **how)
        return B.estimate({"arm": "stock", "loads": {}}, ours, LOAD), added / plain

    (still, true), (drifted, _), (slowed, _) = read(), read(drift=-0.02), read(epoch=0.01)
    for e in (drifted, slowed):
        assert e["boundaries"]["value"] == pytest.approx(still["boundaries"]["value"], abs=0.02 * true)
    assert still["between"]["noise_floor"] is None
    assert drifted["between"]["value"] == pytest.approx(math.expm1(0.02) + still["between"]["value"], abs=1e-4)
    assert slowed["between"]["value"] == pytest.approx(math.expm1(0.01) + still["between"]["value"], abs=1e-4)
    assert slowed["between"]["ci95"][0] > 0
    # with stock split alike, a drift both arms share is stock's side after its switch and leaves the epoch's
    rng = random.Random(5)
    stock, _, _ = arm(rng, "stock", 2, 6, on=False, drift=-0.02)
    ours, _, _ = arm(rng, "ours", 2, 6, on=True, drift=-0.02)
    both = B.estimate(stock, ours, LOAD)["between"]
    assert both["noise_floor"]["value"] == pytest.approx(math.expm1(-0.02), abs=0.004)
    assert both["ci95"][0] < 0 < both["ci95"][1]


def test_levels_fit_each_request_times_each_pass_over_the_clear_cells():
    a, b = [1.0, 2.0, 4.0], [1.0, 1.5, 0.75, 3.0]
    y = [[u * v for u in a] for v in b]
    y[1][2] += 9.0                                                                   # a stopped cell, left out
    clear = [[True] * 3, [True, True, False], [True] * 3, [False] * 3]
    fa, fb = B.levels(y, clear)
    assert fb[3] is None and None not in fa
    for p in range(3):
        for i in range(3):
            assert fa[i] * fb[p] == pytest.approx(a[i] * b[p], abs=1e-9)
    assert B.levels(y, [[True, True, False]] * 4)[0][2] is None
    # a request weighs by its seconds: a short one that doubles moves its pass's level by its share of the pass
    y = [[1.0, 99.0], [1.0, 99.0], [2.0, 99.0]]
    assert B.levels(y, [[True] * 2] * 3)[1][2] / B.levels(y, [[True] * 2] * 3)[1][0] == pytest.approx(1.01, abs=1e-3)


def test_an_estimate_is_of_passes_that_kept_their_requests_at_one_schedule_and_of_a_switch_that_kept_its_times():
    rng = random.Random(7)
    none = {"arm": "stock", "loads": {}}
    ours, _, _ = arm(rng, "ours", 1, 4, on=True)
    # a record of before the boundaries' times were kept, and passes sent another way
    old = {**ours, "switches": {"1": {"epoch": "closed", "record": {"costs_s": [0.5]}}}}
    assert B.estimate(none, old, LOAD) is None and B.text(None, "prod-epoch") == []
    bare = {**ours, "loads": {LOAD: [{k: v for k, v in r.items() if k != "requests"} for r in ours["loads"][LOAD]]}}
    assert B.estimate(none, bare, LOAD) is None
    # one lifetime's arm keeps its switch as it is
    one = {**{k: v for k, v in ours.items() if k != "switches"}, "switch": ours["switches"]["1"]}
    assert B.estimate(none, one, LOAD)["boundaries"] == B.estimate(none, ours, LOAD)["boundaries"]
    moved = {**ours, "loads": {LOAD: [dict(r) for r in ours["loads"][LOAD]]}}
    q = moved["loads"][LOAD][2]["requests"]
    moved["loads"][LOAD][2]["requests"] = {**q, "start": [s + (3.0 if i == 5 else 0.0) for i, s in enumerate(q["start"])]}
    e = B.estimate(none, moved, LOAD)
    assert e == {"refused": "the passes of ours's lifetime 1 do not send their requests at the same offsets"}
    assert B.text(e, "prod-epoch") == [f"  at its boundaries, read on the requests they stopped: not read ({e['refused']})"]


def test_passes_no_boundary_fell_in_and_a_pass_whose_every_request_one_stopped_are_said():
    rng = random.Random(9)
    none = {"arm": "stock", "loads": {}}
    quiet, _, _ = arm(rng, "ours", 1, 4, on=True, spacing=None)
    e = B.estimate(none, quiet, LOAD)
    assert e["boundaries"]["boundaries"] == 0 and e["placebo"] is None and e["between"] is not None
    words = B.text(e, "prod-epoch")
    assert words[0] == "  at its boundaries, read on the requests they stopped: no boundary in the passes of prod-epoch read"
    assert words[1].startswith("  between its boundaries, a pass's seconds less what they added, with the epoch on over off: ")
    assert words[1].endswith("a lifetime's drift assumed nil")
    dense, _, _ = arm(rng, "ours", 1, 4, on=True, spacing=2.0)
    e = B.estimate(none, dense, LOAD)
    # all but the lifetime's first pass, whose first request ends before its first boundary; the passes with the epoch
    # off are given the same boundaries, for the noise floor, and are left out with them. The requests stopped in the
    # one pass read have no other pass to take their level from
    assert e["unread"] == {"passes": 6, "requests": REQUESTS - 1} and e["passes"] == {"on": 1, "elsewhere": 1}
    assert e["between"] is None
    assert B.text(e, "prod-epoch")[-2:] == [
        "  6 passes left out: a boundary stopped every request of theirs",
        f"  NOT READ: {REQUESTS - 1} stopped requests, each stopped in every pass with the epoch on, so what they took "
        "over is in neither line above"]


def test_the_estimate_is_said_under_the_switched_costs_lines_with_its_noise_floor():
    rng = random.Random(11)
    stock, _, _ = arm(rng, "stock", 1, 6, on=False)
    ours, _, _ = arm(rng, "ours", 1, 6, on=True)
    e = B.estimate(stock, ours, LOAD)
    b, placebo = e["boundaries"], e["placebo"]
    first, second = B.text(e, "prod-epoch")
    n = b["boundaries"]
    assert first == (f"  at its boundaries, read on the requests they stopped: {W.pct(b['value'])}{W.ends(b)} of the "
                     f"requests' seconds with the epoch on; {n} boundaries, one stopping {b['stopped'] / n:.1f} requests "
                     f"and costing them {b['cost_s'] / n:.2f} s, {b['stop_s'] / n:.2f} s of it the stop its record "
                     f"holds; the same where no boundary fell, {placebo['boundaries']} times: {W.pct(placebo['value'])}"
                     f"{W.ends(placebo)}")
    assert "stock's side after its switch over before it, taken off: " in second
