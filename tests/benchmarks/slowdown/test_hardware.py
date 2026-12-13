import json
import math
from pathlib import Path

import pytest
from slowdown import hardware, params
from slowdown.hardware import Fleet, Location
from slowdown.params import Registry
from verity.hardware.device import load_card, number

CARD_FILES = Path(__file__).resolve().parents[3] / "calibration/hardware/cards"

REG = Registry.load()
CENSUS_DIR = Path(__file__).resolve().parents[3] / "calibration" / "census"
CENSUS = {d["id"]: d for d in json.loads((CENSUS_DIR / "hardware.json").read_text())}


@pytest.mark.parametrize(("name", "device"), [("h100-hgx", "h100-sxm-80gb-sm"), ("h200-hgx", "h100-sxm-80gb-sm")])
def test_a_location_is_its_census_devices_datasheet_reading_where_the_census_has_them(name, device):
    loc, u = hardware.location(REG, name), hardware.units(REG)
    sheet = {k: next(r for r in CENSUS[f"{device}/{k}"]["readings"] if r["name"] == "datasheet")["flop_per_second"] for k in ("e4m3", "bf16")}
    assert math.isclose(loc.phi, u.gates(loc.devices * sheet["e4m3"]))
    assert math.isclose(REG.param(f"location.{name}.flops").low, loc.devices * sheet["bf16"])
    if name != "h200-hgx":
        assert math.isclose(loc.memory, loc.devices * CENSUS[f"{device}/e4m3"]["memory_bytes"] * 8)


@pytest.mark.parametrize("name", REG.names("fleet"))
def test_every_fleet_is_on_a_location(name):
    f = hardware.fleet(REG, name)
    assert hardware.location(REG, f.location).phi > 0 and f.count > 0 and 0 <= f.eps_unreg < 1


@pytest.mark.parametrize(("name", "datacenters"), [("reference-h100", 1), ("reference-h200", 1), ("reference-b200", 1),
                                                   ("reference-gb200", 1), ("reference-h200-rack4", 1),
                                                   ("reference-gb200-400k", 4)])
def test_the_reference_fleets_are_the_census_datacenters_gpus_or_four_of_it(name, datacenters):
    """The census's reference datacenter (`deployments.json`): a fleet of its machines is it exactly, a machine a
    location, and a fleet of racks is its GPUs to a rack."""
    dc = next(d for d in json.loads((CENSUS_DIR / "deployments.json").read_text()) if d["id"] == params.DATACENTER)
    f = hardware.fleet(REG, name)
    devices = hardware.location(REG, f.location).devices
    assert math.isclose(f.count * devices, datacenters * dc["machines"] * dc["gpus_per_machine"], rel_tol=1e-3)
    assert (name in params.DATACENTER_FLEETS) == (devices == dc["gpus_per_machine"])
    if name in params.DATACENTER_FLEETS:
        assert f.count == dc["machines"]


@pytest.mark.parametrize("name", ["world-h200", "world-nvl72"])
def test_the_world_fleets_serve_the_census_adversary_in_its_monitoring_period(name):
    """`world-inference-2027` (`calibration/census/adversary.json`): its `total_flop` at the fleet's serving MFU."""
    world = next(a for a in json.loads((CENSUS_DIR / "adversary.json").read_text()) if a["id"] == "world-inference-2027")
    f = REG.table(f"fleet.{name}")
    flops = REG[f"location.{f['location']}.flops"]
    assert math.isclose(f["count"], world["total_flop"] / (flops * world["monitoring_period_s"] * f["mfu_serve"]),
                        rel_tol=1e-3)


def test_the_h200_servers_memory_and_links_are_their_cards():
    """Each device holds the H200 card's `store.dram`; each host's boundary carries the DGX H200 card's `link.rate`,
    every network port, at most, and its eight cluster ports alone (`link.cluster`) at least. No data file states
    either (`Registry.load` refuses one that does)."""
    dram, link = load_card("h200-sxm-141gb", directory=CARD_FILES)["store"]["dram"], load_card("dgx-h200", directory=CARD_FILES)["link"]
    for name in params.CARDED:
        loc, links = hardware.location(REG, name), REG.param(f"location.{name}.links")
        assert loc.memory == loc.devices * number(dram) * 8
        assert (links.low, links.value, links.high) == (number(link["cluster"]), loc.hosts * number(link["rate"]),
                                                        loc.hosts * number(link["rate"]))


def test_a_data_file_restating_a_cards_figure_is_refused(tmp_path):
    (tmp_path / "hardware.toml").write_text(params.DATA.joinpath("hardware.toml").read_text()
                                            + '\n[location.h200-hgx.memory]\nvalue = 9.024e12\n')
    with pytest.raises(ValueError, match="read from its cards"):
        Registry.load([tmp_path / "hardware.toml"])


def test_a_rack_of_four_servers_is_four_servers():
    one, four = hardware.location(REG, "h200-hgx"), hardware.location(REG, "h200-hgx-rack4")
    for field in ("devices", "phi", "memory", "hosts", "host_memory", "host_phi", "links"):
        assert math.isclose(getattr(four, field), 4 * getattr(one, field)), field
    assert math.isclose(four.server_memory, one.server_memory)


def test_a_location_without_hosts_is_one_host_with_nothing_counted():
    loc = Location("bare", 8, 1e16, 1e12)
    assert (loc.hosts, loc.host_memory, loc.host_phi, loc.links) == (1, 0.0, 0.0, math.inf)
    assert loc.server_memory == 1e12


def test_a_construction_gets_the_unregistered_leaves_at_their_own_mfu():
    assert Fleet("f", "h200-hgx", 1, 0.01, 0.4, 0.4).unreg_mfu == 0.4
    assert Fleet("f", "h200-hgx", 1, 0.01, 0.4, 0.4, 0.55).unreg_mfu == 0.55


def test_units_is_the_one_conversion_from_flops_to_gates():
    u = hardware.units(REG)
    p = REG.param("units.gates_per_flop")
    assert u.gates_per_flop == p.value and p.ranged and p.status
    assert u.gates(2.0) == 2 * p.value and u.flops(u.gates(3.0)) == pytest.approx(3.0)


def test_a_servers_memory_is_every_tier_over_its_hosts():
    loc = hardware.location(REG, "gb200-nvl72")
    assert loc.server_memory == pytest.approx((loc.memory + loc.host_memory + loc.disk) / loc.hosts)
