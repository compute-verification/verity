"""The launch stream: what a second engine observed and what was read of it, written and answered again in order."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from verity_vllm.errors import Refused
from verity_vllm.kernels.kernel import Entry
from verity_vllm.replay.align import Observed, Storage
from verity_vllm.replay.stream import READ_LIMIT, Recorded, Replayed

LAUNCH = Observed(symbol="toy.rms_norm.default", entry=Entry.DISPATCHER, constants={"eps": "1e-05", "n": np.int64(3)},
                  warps=None, grid=(np.int64(2),), arguments={"x": Storage(allocation=7, offset=0, shape=(2, 4),
                                                                           strides=(4, 1), dtype="bfloat16")},
                  outside=True)


class Engine:
    def restore(self, layout, boundary, waiting) -> None:
        pass

    def step(self, step, joining, finished, keep):
        if step.step == 2:
            raise Refused("launch-diverged", "step 2: scheduled otherwise")
        return ((LAUNCH,),)

    def read(self, rank, launch, argument, end):
        if argument == "big":
            return np.random.default_rng(0).integers(0, 256, 2 * READ_LIMIT, np.uint8)
        if argument == "padded":
            return np.full(4 * READ_LIMIT, -1, np.int32)
        if argument == "absent":
            raise Refused("values-unavailable", "not kept")
        if argument == "unlocated":
            raise Refused("kernel-missing", "no slots")
        return np.arange(6, dtype=np.int32).reshape(2, 3)

    def close(self) -> None:
        pass


def test_a_stream_answers_as_the_engine_did_and_holds_no_large_value(tmp_path: Path) -> None:
    """A read is held compressed, once a step: a large table of padding is held, random bytes past the limit are not."""
    path = tmp_path / "0.jsonl"
    with path.open("w") as f:
        live = Recorded(Engine(), f)
        live.restore(None, NS(boundary=0), ())
        assert live.step(NS(step=1), (), (), ()) == ((LAUNCH,),)
        live.read(0, 0, "slots", False)
        live.read(0, 0, "big", True)
        live.read(0, 0, "padded", False)
        live.read(0, 0, "padded", False)
        for argument in ("absent", "unlocated"):
            with pytest.raises(Refused):
                live.read(0, 0, argument, True)
        with pytest.raises(Refused):
            live.step(NS(step=2), (), (), ())
    again = Replayed(path)
    again.restore(None, NS(boundary=0), ())
    ((seen,),) = again.step(NS(step=1), (), (), ())
    assert seen == LAUNCH and seen.grid == (2,) and type(seen.constants["n"]) is int
    assert (again.read(0, 0, "slots", False) == np.arange(6, dtype=np.int32).reshape(2, 3)).all()
    assert (again.read(0, 0, "padded", False) == -1).all() and path.read_text().count('"padded"') == 1
    for argument, detail in (("big", "more than the stream holds of one value"), ("absent", "not kept"),
                             ("unlocated", "kernel-missing: no slots"), ("other", "not in the stream")):
        with pytest.raises(Refused, match=detail):
            again.read(0, 0, argument, True)
    with pytest.raises(Refused, match="launch-diverged: step 2: scheduled otherwise"):
        again.step(NS(step=2), (), (), ())
    with pytest.raises(Refused, match="launch-diverged: step 3: the stream holds nothing here"):
        again.step(NS(step=3), (), (), ())
    assert path.stat().st_size < READ_LIMIT


def test_failed_alignment_keeps_unread_slots_before_the_next_step_and_at_finish(tmp_path: Path) -> None:
    path = tmp_path / "0.jsonl"
    with path.open("w") as f:
        live = Recorded(Engine(), f, capture_kept=True)
        live.restore(None, NS(boundary=0), ())
        live.step(NS(step=0), (), (), ({(6, "slots", False), (7, "absent", True)},))
        live.step(NS(step=1), (), (), ({(8, "slots", False), (9, "tokens", True)},))
        live.read(0, 9, "tokens", True)
        live.finish_capture()
        live.step(NS(step=3), (), (), ({(10, "application", True)},))
        live.finish_capture()
    assert path.read_text().count('"tokens"') == 1
    again = Replayed(path)
    again.restore(None, NS(boundary=0), ())
    again.step(NS(step=0), (), (), ())
    assert again.read(0, 6, "slots", False).shape == (2, 3)
    with pytest.raises(Refused, match="not kept"):
        again.read(0, 7, "absent", True)
    again.step(NS(step=1), (), (), ())
    assert again.read(0, 8, "slots", False).shape == (2, 3)
    again.step(NS(step=3), (), (), ())
    with pytest.raises(Refused, match="not in the stream"):
        again.read(0, 10, "application", True)


def test_capture_reports_an_oversized_retained_read(tmp_path: Path) -> None:
    with (tmp_path / "0.jsonl").open("w") as f:
        live = Recorded(Engine(), f, capture_kept=True)
        live.step(NS(step=0), (), (), ({(1, "big", True)},))
        live.finish_capture()
        assert live.first_missing and live.first_missing[0] == "values-unavailable"
        assert "more than the stream holds" in live.first_missing[1]


def test_next_launch_event_decodes_only_on_demand(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "0.jsonl"
    with path.open("w") as f:
        live = Recorded(Engine(), f)
        for step in (0, 1):
            live.step(NS(step=step), (), (), ())
            live.read(0, 0, "slots", False)

    decoded = []
    parse = json.loads

    def count(data):
        record = parse(data)
        if "launches" in record:
            decoded.append(record["step"])
        return record

    monkeypatch.setattr(json, "loads", count)
    again = Replayed(path)
    assert decoded == []
    for step in (0, 1):
        assert again.step(NS(step=step), (), (), ()) == ((LAUNCH,),)
        assert again.read(0, 0, "slots", False).shape == (2, 3)
        assert decoded == list(range(step + 1))
    again.close()


@pytest.mark.parametrize("bad", [
    {"read": [0, 0, "slots", False]},  # duplicate
    {"read": [False, 0, "slots", False]}, {"read": [0, 0.0, "slots", False]},
    {"read": [0, 0, "slots", 0]}, {"read": [0, 0, "slots"]},
    {"read": [0, 1, "slots", False], "step": 2},
])
def test_reads_cannot_alias_or_overwrite_one_another(tmp_path, bad):
    path = tmp_path / "0.jsonl"
    with path.open("w") as f:
        live = Recorded(Engine(), f)
        live.step(NS(step=1), (), (), ())
        live.read(0, 0, "slots", False)
        f.write(json.dumps(bad) + "\n")
    again = Replayed(path)
    with pytest.raises(Refused, match="read position"):
        again.step(NS(step=1), (), (), ())
    again.close()


def test_event_indices_are_exact_integers_even_with_other_key_orders(tmp_path):
    path = tmp_path / "0.jsonl"
    path.write_text('{"step":0,"launches":[[]]}\n{"step":true,"launches":[[]]}\n')
    again = Replayed(path)
    assert again.step(NS(step=0), (), (), ()) == ((),)
    with pytest.raises(Refused, match="launch-diverged"):
        again.step(NS(step=1), (), (), ())
    again.close()
