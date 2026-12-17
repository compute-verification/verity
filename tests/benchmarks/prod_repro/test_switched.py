"""The cost read inside switched server lifetimes (switched.py), on synthetic passes: a pass's log seconds are a level
for its lifetime, the log of its engine steps at a slope, the epoch's cost where it is on, a drift on the side after
the switch, and noise of the spread measured between a lifetime's passes."""
from __future__ import annotations

import math
import random

import pytest
import switched as W

LOAD = "agentic@4"
#: the spreads measured on the full model's passes, on a log scale: between a lifetime's passes once steps are fitted,
#: between lifetimes, and of a pass's engine steps; and the fitted slope of log seconds on log steps. A pass's whole
#: spread, with its steps' share, is about what the full model's passes hold without steps fitted
SIGMA, BETWEEN, STEPS_SD, SLOPE = 0.0174, 0.0081, 0.05, 0.82


def arms(rng: random.Random, cost: float, ours: int, stock: int, k: int, sigma: float = SIGMA,
         between: float = BETWEEN, drift: float = 0.0, carry: float = 0.0, moves_steps: float = 0.0,
         split_stock: bool = True, steps_sd: float = STEPS_SD) -> tuple[dict, dict]:
    """Stock's and ours's metrics as `serve_tax.lifetimes` gives them: ``ours`` lifetimes of ours, each ``k`` passes
    with the epoch on then ``k`` off, and ``stock`` lifetimes of stock, each ``2k`` passes, switched alike where
    ``split_stock``. ``carry`` slows ours's passes after the switch, and ``moves_steps`` scales the steps of a pass with
    the epoch on."""
    def side(name: str, lives: int, switched: bool | None) -> dict:
        reps = []
        for life in range(1, lives + 1):
            level = rng.gauss(0.0, between)
            for p in range(1, 2 * k + 1):
                after = p > k
                on = name == "ours" and not after
                steps = 4000.0 * math.exp(rng.gauss(0.0, steps_sd) + (moves_steps if on else 0.0))
                y = (math.log(30.0) + SLOPE * math.log(steps) + level + (math.log1p(cost) if on else 0.0)
                     + (drift if after else 0.0) + (carry if name == "ours" and after else 0.0) + rng.gauss(0.0, sigma))
                reps.append({"rep": (life - 1) * 2 * k + p, "pass": p, "lifetime": life,
                             "switched": after if switched else None, "span_s": math.exp(y), "steps": steps,
                             "preemptions": 9.0 if on else 0.0, "sent": 48, "ok": 48, "output_tokens": 36711})
        return {"arm": name, "loads": {LOAD: reps}}

    return side("stock", stock, split_stock), side("ours", ours, True)


def estimate(stock: dict, ours: dict, target: float = 1.0) -> dict:
    return W.estimate(W.passes(stock, ours, LOAD), target)


def test_t95_is_students_t():
    assert [round(W.t95(d), 3) for d in (1, 2, 5, 9, 10, 20, 30, 60)] == [12.706, 4.303, 2.571, 2.262, 2.228, 2.086,
                                                                          2.042, 2.0]
    with pytest.raises(ValueError):
        W.t95(0)


QUIET = {"sigma": 0.002, "steps_sd": 0.002}


def test_it_recovers_a_planted_cost_and_says_it_is_under_the_target():
    e = estimate(*arms(random.Random(1), 0.004, 2, 2, 6, between=0.02, **QUIET))
    assert e["measured"] and e["design"] == W.SPLIT
    assert e["value"] == pytest.approx(0.004, abs=0.001)
    assert e["ci95"][0] < 0.004 < e["ci95"][1]
    assert e["at_equal_steps"]["value"] == pytest.approx(0.004, abs=0.001)
    assert (e["verdict"], e["resolved"]) == (W.UNDER, True)
    assert e["passes"] == {"ours_on": 12, "ours_off": 12, "stock": 24}
    assert e["lifetimes"] == {"ours": 2, "stock": 2, "stock_split": 2}
    assert e["preemptions"] == {"on": 108.0, "off": 0.0}
    # the noise floor is stock's own side after the switch over before it, with nothing planted there
    assert e["noise_floor"]["value"] == pytest.approx(0.0, abs=0.002) and not e["noise_floor"]["leaves_out_zero"]
    # a cost planted over the target, with as tight an interval, is over it
    over = estimate(*arms(random.Random(2), 0.03, 2, 2, 6, **QUIET))
    assert over["verdict"] == W.OVER and over["ci95"][0] > 0.01


@pytest.mark.parametrize(("ours", "stock", "split"), [(2, 2, True), (1, 0, False), (2, 1, False)])
def test_its_interval_covers_the_planted_cost_at_the_stated_rate(ours: int, stock: int, split: bool):
    """At the spreads measured on the full model, 400 simulated jobs of each design: the 95% interval holds the
    planted cost in 92% to 98% of them (two and a half binomial standard deviations about 95%), the verdict's whole
    effect with its steps' spread in it, and the cost at equal steps beside it."""
    rng, cost, hits, held = random.Random(7), 0.005, 0, 0
    for _ in range(400):
        e = estimate(*arms(rng, cost, ours, stock, 4, split_stock=split))
        hits += e["ci95"][0] <= cost <= e["ci95"][1]
        held += e["at_equal_steps"]["ci95"][0] <= cost <= e["at_equal_steps"]["ci95"][1]
    assert 0.92 <= hits / 400 <= 0.98 and 0.92 <= held / 400 <= 0.98


def test_an_interval_wider_than_the_target_allows_is_not_resolved():
    e = estimate(*arms(random.Random(4), 0.005, 1, 1, 3))
    assert e["half_width"] > 0.005
    assert (e["resolved"], e["verdict"]) == (False, W.NOT_SHOWN)
    # the same interval resolves a target it is narrow against
    assert W.estimate(W.passes(*arms(random.Random(4), 0.005, 1, 1, 3), LOAD), 100 * 2 * e["half_width"])["resolved"]


def test_stock_split_alike_takes_off_a_lifetimes_drift_that_on_then_off_alone_counts():
    rng = random.Random(4)
    stock, ours = arms(rng, 0.0, 2, 2, 6, drift=-0.02, **QUIET)
    assert estimate(stock, ours)["value"] == pytest.approx(0.0, abs=0.002)
    alone = estimate({"arm": "stock", "loads": {LOAD: []}}, ours)
    assert alone["design"] == W.ON_OFF and alone["noise_floor"] is None
    assert alone["value"] == pytest.approx(math.expm1(0.02), abs=0.002)


@pytest.mark.parametrize("moves", [-0.04, 0.03])
def test_a_cost_through_the_steps_is_the_verdicts_and_not_the_cost_at_equal_steps(moves: float):
    """The epoch costs nothing at equal steps but removes (or adds) engine steps: the whole effect is what those
    steps cost, and the verdict says so; the cost at equal steps, beside it, misses it."""
    e = estimate(*arms(random.Random(5), 0.0, 3, 3, 6, moves_steps=moves, between=0.001, sigma=0.0005, steps_sd=0.005))
    whole = math.expm1(SLOPE * moves)
    assert e["ci95"][0] <= whole <= e["ci95"][1] and e["half_width"] < abs(whole) / 3
    assert e["verdict"] == (W.UNDER if moves < 0 else W.OVER)
    held = e["at_equal_steps"]
    assert held["value"] == pytest.approx(0.0, abs=0.003) and not held["ci95"][0] <= whole <= held["ci95"][1]
    assert held["slope"][0] == pytest.approx(SLOPE, abs=0.05)
    assert e["steps"]["moved"] and e["steps"]["ci95"][0] <= math.expm1(moves) <= e["steps"]["ci95"][1]
    # the omitted steps account for the difference exactly: the slope times the epoch's effect on them
    assert math.log1p(e["value"]) == pytest.approx(
        math.log1p(held["value"]) + held["slope"][0] * math.log1p(e["steps"]["value"]), abs=1e-9)


def test_it_says_where_the_epoch_carried_over():
    planted = {"between": 0.001, **QUIET}
    e = estimate(*arms(random.Random(5), 0.0, 3, 3, 6, carry=0.01, **planted))
    # the passes after the switch are slower by what carried over, which the estimate takes for a negative cost
    assert e["value"] == pytest.approx(math.expm1(-0.01), abs=0.003)
    assert e["carry_over"]["value"] == pytest.approx(0.01, abs=0.004) and e["carry_over"]["ci95"][0] > 0
    assert e["carry_over"]["lifetimes"] == {"ours": 3, "stock": 3}
    still = estimate(*arms(random.Random(5), 0.0, 3, 3, 6, **planted))
    assert not still["steps"]["moved"] and still["carry_over"]["ci95"][0] <= 0 <= still["carry_over"]["ci95"][1]
    assert still["value"] == pytest.approx(0.0, abs=0.003)


def test_it_refuses_passes_it_cannot_read():
    stock, ours = arms(random.Random(6), 0.0, 1, 1, 3)
    unswitched = {"arm": "ours", "loads": {LOAD: [r | {"switched": False} for r in ours["loads"][LOAD]]}}
    assert estimate(stock, unswitched) == {"measured": False, "why": W.estimate([], 1.0)["why"]}
    short = {"arm": "ours", "loads": {LOAD: [dict(r, ok=47) if r["pass"] == 2 else r for r in ours["loads"][LOAD]]}}
    assert "same work" in estimate(stock, short)["why"]
    assert not W.switched(stock | {"loads": {LOAD: [r | {"switched": None} for r in stock["loads"][LOAD]]}}, LOAD)
    assert W.switched(ours, LOAD)


def test_the_epochs_own_record_pools_its_lifetimes_boundaries_and_says_what_it_does_not_see():
    life = {"boundaries": 2, "steps": 900, "costs_s": [0.1, 0.3], "recorder_s": 0.5, "serving_s": 100.0}
    ours = {"switches": {"1": {"epoch": "closed", "record": life},
                         "2": {"epoch": "closed", "record": life | {"costs_s": [0.2, 0.2]}}}}
    r = W.record(ours)
    assert (r["lifetimes"], r["boundaries"], r["cost_s"], r["recorder_s"]) == (2, 4, pytest.approx(0.8), 1.0)
    assert r["share"] == pytest.approx(1.8 / 200.0)
    half = W.t95(3) * math.sqrt(sum((c - 0.2) ** 2 for c in (0.1, 0.3, 0.2, 0.2)) / 3) * 2
    assert r["ci95"] == pytest.approx([(0.8 - half + 1.0) / 200.0, (0.8 + half + 1.0) / 200.0])
    # one lifetime's arm keeps its switch as it is
    assert W.record({"switch": {"epoch": "closed", "record": life}})["share"] == pytest.approx(0.9 / 100.0)
    assert W.record({"switch": {"epoch": "closed", "record": {"refused": "OSError: gone"}}}) == {"refused": "OSError: gone"}
    assert W.record({"switch": {"epoch": None}}) is None
    # passes that hold no boundary: the recorder's seconds alone
    none = W.record({"switch": {"epoch": "closed", "record": life | {"boundaries": 0, "costs_s": []}}})
    assert (none["cost_s"], none["share"], none["ci95"]) == (0, pytest.approx(0.5 / 100.0), None)
    stock, mine = arms(random.Random(8), 0.004, 2, 2, 6, **QUIET)
    c = W.cost(stock, mine | ours, LOAD, 1.0)
    words = "\n".join(W.text(c, "prod-topk-kv-writes", "prod-epoch"))
    assert f"the epoch's own record of its passes on: +0.90% [{100 * r['ci95'][0]:+.2f}%" in words
    assert f"which the record does not see: {100 * (c['value'] - 0.009):+.2f}%" in words


def test_the_cost_line_is_the_estimate_with_no_metric_and_its_text_says_each_assumption():
    stock, ours = arms(random.Random(8), 0.004, 2, 2, 6, **QUIET)
    c = W.cost(stock, ours, LOAD, 1.0)
    assert (c["measured"], c["metric"], c["stands"], c["verdict"]) == (True, None, False, W.UNDER)
    assert c["value"] == c["switched"]["value"]
    words = "\n".join(W.text(c, "prod-topk-kv-writes", "prod-epoch"))
    for said in ("whole effect, 95% interval", "resolved", "noise floor", "carry-over", "at equal engine steps, in no "
                 "verdict", "preemptions"):
        assert said in words
    assert "whole effect" in c["how"]["by"]


def test_a_pass_sent_at_fixed_offsets_is_read_by_its_requests_latencies_summed():
    """The offsets fix a pass's span, so its serving time is its requests' latencies summed (``requests_s``)."""
    arm = {"loads": {"agentic@4": [{"rep": 2, "span_s": 13.5, "requests_s": 40.0, "switched": False},
                                   {"rep": 3, "span_s": 13.5, "switched": True}]}}
    assert [r["seconds"] for r in W.passes({"loads": {}}, arm, "agentic")] == [40.0, 13.5]
