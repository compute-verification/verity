"""`verity bench exfiltration`'s planner: the rule that reads a scope's rows off at a share of total compute and the
rule that reads how its proving is priced from the row's plan, on small rows; then the figures a hand computation gave
on the fixture's rows."""

from __future__ import annotations

import pytest
from exfiltration_helpers import (
    row,
)
from verity_bench import exfiltration as E

#: the total is 0.02 + 2β and the bound 1/β, so at 10% β is 0.04 and the bound 25 bits, counted twice at λ = 2; the
#: rows are priced over 3 / 0.5 = 6 requests, where their `requests` field says 7
TOY = [row(0.02, 0.06, 50.0), row(0.03, 0.08, 100 / 3), row(0.05, 0.12, 20.0)]


def test_a_scope_is_read_at_the_budget_where_its_total_is_the_share():
    at = E.at_share("world year", "r1", TOY[::-1], 0.10)
    assert at["beta"] == pytest.approx(0.04) and at["inside"] and at["residual"] < 1e-15
    assert at["bound"]["bits"] == pytest.approx(25.0) and at["lambda"] == 2.0 and at["bits"] == pytest.approx(50.0)
    assert at["GB"] == pytest.approx(50.0 / 8e9) and (at["compute"], at["period"]) == ("world", "year")
    assert at["parts"] == pytest.approx({"serve": 0.01, "prove": 0.09})
    assert (at["delta"], at["output_bits"], at["gpu_seconds"], at["weights_bits"]) == (0.01, 8.0, 4.0, 100.0)
    assert at["pinned"] == [0.02, 0.03, 0.05] and at["priced"] is None
    # the requests are the count the rows are priced over, not the field that names another request's
    assert at["requests"] == 6.0
    # at a pinned budget it is that row's bound, and past the last the line through the nearest two, said to be so
    assert E.at_share("world year", "r1", TOY, 0.08)["bound"]["bits"] == pytest.approx(100 / 3)
    past = E.at_share("world year", "r1", TOY, 0.14)
    assert past["beta"] == pytest.approx(0.06) and not past["inside"] and past["bound"]["bits"] == pytest.approx(100 / 6)

    with pytest.raises(ValueError, match="r1's world year rows pin 1 audit budgets, 1 distinct"):
        E.at_share("world year", "r1", TOY[:1], 0.10)
    with pytest.raises(ValueError, match="pin 3 audit budgets, 2 distinct"):
        E.at_share("world year", "r1", [*TOY[:2], TOY[0]], 0.10)
    with pytest.raises(ValueError, match="rows differ in delta, gpu_seconds, which one plan holds fixed"):
        E.at_share("world year", "r1", [*TOY[:2], TOY[2] | {"delta_seen": 0.02, "gpu_seconds": 5.0}], 0.10)
    with pytest.raises(ValueError, match="rows differ in requests, which one plan holds fixed"):
        E.at_share("world year", "r1", [*TOY[:2], TOY[2] | {"q": 0.25}], 0.10)
    with pytest.raises(ValueError, match="rows don't say what requests they are priced over \\(`replay_sample / q`\\)"):
        E.at_share("world year", "r1", [{k: v for k, v in r.items() if k != "q"} for r in TOY], 0.10)
    with pytest.raises(ValueError, match="r1's world year rows are 2 variants of the row \\(h1lin, h8lin\\), each on its own "
                                         "premises: a run of record holds one"):
        E.at_share("world year", "r1", [r | {"h8": h} for r in TOY for h in ("h8lin", "h1lin")], 0.10)
    with pytest.raises(ValueError, match="spend 2.00% of the compute before any audit: no audit budget brings the total to 1.00%"):
        E.at_share("world year", "r1", TOY, 0.01)


def test_proving_time_is_priced_by_the_rows_plan_not_by_the_rows_own_shares():
    """The shares are the plan's cells', summed by block family; how a family is priced is the rows' account, whose own
    shares, written before the row's levers multiply its blocks, are not read. A plan is held to its rows."""

    split = {"families": {"A_v1": {"priced": ["measured"], "share": 0.97}, "B_v1": {"priced": ["computed"], "share": 0.01},
                          "C_v1": {"priced": ["computed", "measured"], "share": 0.01},
                          "D_v1": {"priced": ["measured"], "share": 0.01}}}
    rows = [r | {"split": split} for r in TOY]
    plan = {"scope": "world year", "beta": 0.04, "q": 0.25, "replay_sample": 1.5, "bound_bits": 25.0,
            "cells": [{"block": "B_v1{K=1}", "share": 0.5}, {"block": "A_v1{K=1}", "share": 0.125},
                      {"block": "C_v1{K=2}", "share": 0.125}, {"block": "B_v1{K=2}", "share": 0.0625},
                      {"block": "D_v1", "share": 0.0625}, {"block": "E_v1{K=1}", "share": 0.0625}],
            "left_out": [{"block": "Copy[8 bits]", "share": 0.0625}]}
    priced = E.at_share("world year", "r1", rows, 0.10, ("r2", plan))["priced"]
    assert (priced["of"], priced["run"], priced["beta"]) == ("plan", "r2", 0.04)
    assert priced["ways"] == {
        "computed": {"share": 0.5625, "families": {"B_v1": 0.5625}},
        "measured": {"share": 0.1875, "families": {"A_v1": 0.125, "D_v1": 0.0625}},
        "measured and computed": {"share": 0.125, "families": {"C_v1": 0.125}},
        E.UNSTATED: {"share": 0.125, "families": {"E_v1": 0.0625, "Copy[8 bits]": 0.0625}}}
    assert sum(w["share"] for w in priced["ways"].values()) == 1.0
    assert E.at_share("world year", "r1", rows, 0.10)["priced"] is None

    with pytest.raises(ValueError, match="r2's plan of the world year is priced over 12 requests and r1's rows over 6: it is "
                                         "not these rows' plan"):
        E.at_share("world year", "r1", rows, 0.10, ("r2", plan | {"q": 0.125}))
    with pytest.raises(ValueError, match="r2's plan of the world year bounds 0.0 GB at β = 4.0000%, where r1's rows give "
                                         "0.0 GB: it is not these rows' plan"):
        E.at_share("world year", "r1", rows, 0.10, ("r2", plan | {"bound_bits": 50.0}))
    assert E.at_share("world year", "r1", rows, 0.10, ("r2", plan | {"bound_bits": 25.0 * (1 + 5e-4)}))["priced"]

    # rows whose `split` says it is at the row's q and sampled replays hold their own plans: the one at the pinned
    # budget nearest is read, shares and all; a plan of record is read before it; a `split` at another q is no plan
    own = [r | {"split": split | {"q": r["q"], "replay_sample": r["replay_sample"] * (1 + 1e-12)}} for r in TOY]
    priced = E.at_share("world year", "r1", own, 0.10)["priced"]
    assert (priced["of"], priced["run"], priced["beta"]) == ("rows", "r1", 0.03)
    assert {k: (w["share"], list(w["families"])) for k, w in priced["ways"].items()} == {
        "measured": (0.98, ["A_v1", "D_v1"]), "computed": (0.01, ["B_v1"]), "measured and computed": (0.01, ["C_v1"])}
    assert E.at_share("world year", "r1", own, 0.115)["priced"]["beta"] == 0.05
    assert E.at_share("world year", "r1", own, 0.10, ("r2", plan))["priced"]["of"] == "plan"
    other = [r | {"split": split | {"q": r["q"] / 2, "replay_sample": r["replay_sample"]}} for r in TOY]
    assert E.at_share("world year", "r1", other, 0.10)["priced"] is None


def test_a_family_priced_several_ways_is_split_by_its_ways_and_only_an_own_row_is_measured():
    """A family whose split gives its share by way (`ways`: a table's own row, the Lean verifier at the driver's
    modeled price, a family's row) has its plan's share split in their proportion, not printed under one joined way;
    the Inputs mark a block type's own steady-state row measured, and a family's row and the Lean verifier modeled."""

    split = {"families": {"A_v1": {"priced": ["modeled", "steady"], "share": 0.9, "ways": {"steady": 0.6, "modeled": 0.3}},
                          "B_v1": {"priced": ["family"], "share": 0.1, "ways": {"family": 0.1}}}}
    own = [r | {"split": split | {"q": r["q"], "replay_sample": r["replay_sample"]}} for r in TOY]
    plan = {"scope": "world year", "beta": 0.04, "q": 0.5, "replay_sample": 3.0, "bound_bits": 25.0,
            "cells": [{"block": "A_v1{K=1}", "share": 0.75}, {"block": "B_v1", "share": 0.25}]}
    for at in (E.at_share("world year", "r1", own, 0.10, ("r2", plan)), E.at_share("world year", "r1", own, 0.10)):
        ways = at["priced"]["ways"]
        assert set(ways) == {"steady", "modeled", "family"}
        assert sum(w["share"] for w in ways.values()) == pytest.approx(1.0, abs=1e-12)
    ways = E.at_share("world year", "r1", own, 0.10, ("r2", plan))["priced"]["ways"]
    assert {k: (round(w["share"], 12), w["families"]) for k, w in ways.items()} == {
        "steady": (0.5, {"A_v1": pytest.approx(0.5)}), "modeled": (0.25, {"A_v1": pytest.approx(0.25)}),
        "family": (0.25, {"B_v1": 0.25})}
    point = E.at_share("world year", "r1", own, 0.10, ("r2", plan))
    marks = {i["input"]: i["mark"] for i in E._inputs({"world year": point}, ["r1"], {"inputs": {}},
                                                       {"at_zero_in": [], "GB": None}, 0.10, 0.003, E.ROW)}
    assert {k: v for k, v in marks.items() if k.startswith("proving priced")} == {
        "proving priced steady": "measured", "proving priced modeled": "modeled", "proving priced family": "modeled"}
