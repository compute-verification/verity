"""`engine_classes.devices`: an engine class is registered on every card its stored rows at its world name, and a card no card
file names is refused by name.  The rows and cards here are synthetic: no stored workload or card file is read."""
from __future__ import annotations

import pytest

from verity_vllm.engine.profiles import engine_classes as EC
from verity_vllm.errors import Refused

ROWS = ["ckpt__fp8__dev1__tp8__b1__i256__o32.json", "ckpt__fp8__dev2__tp8__b8__i256__o32.json",
        "ckpt__fp8__dev3__tp2__b1__i256__o32.json", "other__fp8__dev4__tp8__b1__i256__o32.json"]


@pytest.fixture
def rows(monkeypatch):
    names = {"dev1": "Device One", "dev2": "Device Two", "dev3": "Device Three"}
    monkeypatch.setattr(EC, "stored_workloads", lambda: ROWS)
    monkeypatch.setattr(EC, "class_device_name", names.get)
    monkeypatch.setitem(EC.CHECKPOINTS, "G", "ckpt__fp8")
    EC.rows_device_names.cache_clear()
    yield names
    EC.rows_device_names.cache_clear()


def test_a_class_is_on_every_card_its_rows_at_its_world_name(rows):
    assert EC.devices("G") == ("Device One", "Device Two")
    assert EC.rows_device_names("ckpt__fp8", 2) == ("Device Three",)


def test_a_world_with_no_rows_is_refused(rows):
    with pytest.raises(Refused, match="the stored rows of ckpt__fp8 at TP4 name no card"):
        EC.rows_device_names("ckpt__fp8", 4)


def test_a_card_no_card_file_names_is_refused_by_name(rows):
    del rows["dev2"]
    with pytest.raises(Refused, match="name 'dev2', which no GPU card file states one reported name of"):
        EC.devices("G")
