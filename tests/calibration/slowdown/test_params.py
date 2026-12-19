import json
import numbers
import re
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from slowdown import params
from slowdown.params import Param, Registry

from verity import protocol

REG = Registry.load()
CENSUS = Path(__file__).resolve().parents[3] / "calibration" / "census"


def entries(path: Path) -> dict[str, dict]:
    return {e["id"]: e for e in json.loads(path.read_text())}


def test_every_number_says_where_it_comes_from():
    unsourced = [p.key for p in REG.params() if isinstance(p.value, numbers.Number) and not isinstance(p.value, bool)
                 and not p.source]
    assert not unsourced, f"give these a source in data/*.toml: {unsourced}"


def test_every_range_holds_its_value():
    bad = [p.key for p in REG.params() if p.ranged and not min(p.low, p.high) <= p.value <= max(p.low, p.high)]
    assert not bad


def test_what_another_file_states_is_read_from_it_and_no_file_restates_it(tmp_path):
    """Each parameter of `params.sourced` is the value its source states: core's monitoring periods; the
    calibrations' `K`, `Γ`, and the least and greatest `K` as the range. A file under `data/` that sets one of their
    keys is refused. The session policy's `K` is its layer's, held to the calibration's, with the same range read: a
    file that gives it a range is refused.

    The census's numbers are the one exception, and it is a rule: `verity` takes the census's numbers as parameters and
    never reads it. So the registry reads no census. The layers state the reference datacenter's machines, the world's
    active parameters and the session policy's `Γ` at the world's model, each naming the census as its source, and this
    test holds each equal to the census, which it reads from here."""
    calibrations = entries(params.CALIBRATIONS)
    raw, ks = calibrations["kimi-k2-1m-raw"], [c["K"] for c in calibrations.values()]
    k = (raw["K"], min(ks), max(ks))
    want = {f"horizon.{name}.seconds": (seconds, None, None) for name, seconds in protocol.MONITORING_PERIODS}
    want |= {
        "policy.kimi-k2-1m-raw.gamma": (raw["Gamma"], None, None),
        "policy.kimi-k2-1m-raw.k": k,
    }
    sourced = params.sourced()
    assert {p.key: (p.value, p.low, p.high) for p in sourced} == want
    for p in sourced:
        assert REG.param(p.key) == p and p.source and p.status in params.STATUSES, p.key
        table, _, leaf = p.key.rpartition(".")
        restated = tmp_path / f"{table}.toml"
        restated.write_text(f"[{table}]\n{leaf} = {{ value = {p.value!r} }}\n")
        with pytest.raises(ValueError, match=f"{re.escape(p.key)} is set twice"):
            Registry.load([restated])
    assert params.ranges() == {"policy.v4-pro-session.k": k[1:]}
    ruled = REG.param("policy.v4-pro-session.k")
    assert (ruled.value, ruled.low, ruled.high) == k and ruled.source and ruled.status == "ruled"
    ranged = tmp_path / "ranged.toml"
    ranged.write_text(f"[policy.v4-pro-session]\nk = {{ value = {ruled.value!r}, high = {ruled.high!r} }}\n")
    with pytest.raises(ValueError, match="policy.v4-pro-session.k's range is read from its source"):
        Registry.load([ranged])
    dc = entries(CENSUS / "deployments.json")[params.DATACENTER]
    world = entries(CENSUS / "adversary.json")[params.WORLD]
    assert world["model"].lower() == params.WORLD_MODEL
    stated = {f"fleet.{fleet}.count": dc["machines"] for fleet in params.DATACENTER_FLEETS}
    stated |= {
        f"model.{params.WORLD_MODEL}.n_active": world["active_params"],
        "policy.v4-pro-session.gamma": raw["K"] / raw["b_tok"] * world["flop_per_active_param_per_token"]
        * world["active_params"],
    }
    assert not set(stated) & {p.key for p in sourced}
    for key, value in stated.items():
        p = REG.param(key)
        assert (p.value, type(p.value), p.low, p.high) == (value, type(value), None, None), key
        assert "calibration/census/" in p.source and p.status in params.STATUSES, key


def test_an_override_of_a_key_that_does_not_exist_is_an_error():
    with pytest.raises(KeyError, match="no parameter"):
        REG.override({"fleet.reference-h200.drak": 0.1})
    assert REG.override({"fleet.reference-h200.eps_unreg": 0.1})["fleet.reference-h200.eps_unreg"] == 0.1
    assert REG["fleet.reference-h200.eps_unreg"] != 0.1


def test_an_override_by_a_param_replaces_its_range_source_and_status():
    p = Param("any", 300.0, "gate/FLOP", source="a count on one design", status="derived")
    q = REG.override({"units.gates_per_flop": p}).param("units.gates_per_flop")
    assert q == replace(p, key="units.gates_per_flop") and not q.ranged and REG.param("units.gates_per_flop").ranged
    with pytest.raises(KeyError, match="no parameter"):
        REG.override({"units.gates_per_flp": p})


def test_a_table_with_a_key_its_class_lacks_is_refused():
    @dataclass(frozen=True)
    class Narrow:
        name: str
        count: float

    with pytest.raises(ValueError, match="not fields of Narrow"):
        REG.fields(Narrow, "fleet.reference-h200")
