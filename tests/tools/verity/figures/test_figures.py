"""The figures' interface on a hand-made census, and SPOT's cryptographic error: its parameters against their files, its
terms and pooling by hand, and the command."""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from tools.verity.figures import __main__ as M
from tools.verity.figures import spot
from tools.verity.figures.figure import Figure, Scope, scopes, table

P = spot.params()


def _census(tmp_path: Path) -> Path:
    (tmp_path / "deployments.json").write_text(json.dumps(
        [{"role": "other"}, {"role": "reference", "machines": 3, "gpus_per_machine": 8, "window_s": 600}]))
    (tmp_path / "adversary.json").write_text(json.dumps([{"role": "reference", "h100_equivalents": 80.0}]))
    return tmp_path


def test_scopes_are_the_census_reference_datacenter_and_the_world_as_its_machines(tmp_path: Path) -> None:
    assert scopes(_census(tmp_path)) == (Scope("datacenter", 3, 24, 600), Scope("world", 10, 80, 600))


def test_the_table_is_every_scope_over_a_window_and_each_monitoring_period(tmp_path: Path) -> None:
    plays = Figure("plays", "plays", "G", lambda: {}, lambda p, s, secs: s.machines * secs // s.window_s)
    rows = table(plays, _census(tmp_path))
    got = {(r["scope"], r["span"]): r["value"] for r in rows}
    assert got[("datacenter", "window")] == 3 and got[("world", "window")] == 10
    assert got[("datacenter", "week")] == 3 * 7 * 144 and got[("world", "year")] == 10 * 365 * 144
    assert len(rows) == 8 and {r["unit"] for r in rows} == {"plays"}


def test_the_parameters_the_configuration_determines_are_read_from_their_files() -> None:
    s = spot.schedule()
    assert (s["m_max"], s["queries"], s["levels"], s["k0"], s["log_len"]) == (35, 277, 7, 6, 23)
    assert (s["k_pad"], s["inner_log_inv_rate"], s["rounds_log"]) == (192, 3, 9)
    # PadLayout.len at m = kLog = 35, k₀ = 6: 204 + 2·29 + 2·29 + 4·6 = 344; nextPow2(344 + 192) · 2^3
    assert spot.inner_n(35, 35, 6, 192, 3) == 1024 * 8
    want = {"positions": 2 ** 17, "N": 2 ** 13, "levels": 7, "log_len": 23, "queries": 277, "rounds": 1025,
            "max_leaves": 2 ** 49, "calls_mul": 2, "table_bound": Fraction(1, 2 ** 205)}
    assert {k: P[k].value for k in want} == want
    assert all(p.source for p in P.values()) and spot.card_rate() <= P["hash_rate"].value


def test_the_closed_terms_by_hand() -> None:
    t = spot.terms(P)
    assert t["hiding"] == (Fraction(1, 2 ** 207), 0, 0) and t["file_finders"] == (Fraction(1, 2 ** 510), 0, 0)
    assert t["read_finder"] == t["forgery"] == (0, Fraction(1, 2 ** 255), 0)
    assert t["roots"] == (Fraction(2 ** 40, 2 ** 256), 0, 0)
    k, rho = P["k"].value, P["rho"].value
    assert t["binding"][1] == 2 ** 17 / (1 - rho) * 2 * (1 + k) / 2 ** 256
    assert t["binding_w"] == (2 ** 17 / (1 - rho) * 2 * 2 ** 40 * (1 + k) / 2 ** 256, 0, 0)


def test_a_span_pools_its_plays_and_the_scopes_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spot, "terms", lambda p: {"x": (Fraction(1, 2 ** 10), Fraction(1, 2 ** 40), Fraction(1, 2 ** 70))})
    one = Scope("one", 1, 1, 1)
    # a play at 2^33 calls: 2^-10 + 2^33·2^-40 + 2^66·2^-70 = 2^-10 + 2^-7 + 2^-4
    assert spot.total(P, one, 1) == Fraction(1, 2 ** 10) + Fraction(1, 2 ** 7) + Fraction(1, 2 ** 4)
    # two plays at 2^34 calls in all: 2·2^-10 + 2^34·2^-40 + 2^68·2^-70
    assert spot.total(P, one, 2) == Fraction(2, 2 ** 10) + Fraction(1, 2 ** 6) + Fraction(1, 2 ** 2)
    assert spot.SHARE.value(P, one, 2) == spot.log2(spot.total(P, one, 2) / 2)


def test_k_is_where_the_headline_is_least_and_rho_the_least_it_admits() -> None:
    k, rho = P["k"].value, P["rho"].value
    assert rho == Fraction(2 ** 23) / (spot.E_LOW * k) < 1
    world = {s.name: s for s in scopes()}["world"]
    best = spot.total(P, world, 30 * 86400)
    for other in (int(k * Fraction(65, 64)), int(k * Fraction(63, 64)), 2 ** 23, 2 ** 25):
        assert spot.total(spot.with_k(P, other), world, 30 * 86400) >= best


def test_irrationals_are_bounded_on_the_safe_side() -> None:
    for x in (Fraction(4), Fraction(1, 2 ** 513), Fraction(2 ** 23 * 277)):
        s = spot.sqrt_up(x)
        assert x <= s * s <= x * (1 + Fraction(1, 2 ** 60)) ** 2
    assert spot.E_LOW < Fraction(27182819, 10 ** 7)


def test_the_command_prints_every_figure_and_a_named_ones_parameters(capsys: pytest.CaptureFixture[str]) -> None:
    assert M.main(["--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["figure"] for r in rows} == set(M.FIGURES) and len(rows) == 8 * len(M.FIGURES)
    err = {(r["scope"], r["span"]): r["value"] for r in rows if r["figure"] == "spot-crypto-error"}
    assert err[("datacenter", "year")] < err[("world", "year")] and err[("world", "week")] < err[("world", "year")]
    assert M.main(["spot-crypto-error"]) == 0
    out = capsys.readouterr().out
    assert spot.GUARANTEE in out and "table_bound = 2^-205" in out and "spot-crypto-error-share" not in out

