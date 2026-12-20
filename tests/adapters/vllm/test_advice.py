"""The advice holds choices only, in one spelling: every record reads back from its line, any other line is refused,
a sampling request carries its seed, and a header that is not its configuration served is refused by name."""

from __future__ import annotations

import dataclasses
import json
import re
import tomllib
import typing
from collections.abc import Callable
from typing import Any

import pytest

from verity_vllm import advice as A
from verity_vllm import configuration as C
from verity_vllm.errors import Refused

CONFIGURATION = C.load(next(iter(tomllib.loads(C.SUPPORTED.read_text()))))
PINS = ("first-pin", "second-pin")


def header(c: C.Configuration = CONFIGURATION, pins: tuple[str, ...] = PINS, **edit: Any) -> A.Header:
    """The header of ``c`` served with ``pins`` armed, ``edit`` changed."""
    h = A.Header(configuration=c.name, vllm=c.build.vllm, libraries=dict(c.build.libraries),
                 devices=tuple(A.Device(name=c.card.drivers[0], capability=c.card.capability, sms=c.card.sms)
                               for _ in range(c.world)),
                 mode=c.mode, kv_cache_dtype=c.kv_cache_dtype, drafting=c.drafting, capture_sizes=c.capture_sizes,
                 engine=dict(c.engine), environment=dict(c.environment), pins=pins)
    return dataclasses.replace(h, **edit)


RECORDS: list[A.Record] = [
    header(),
    header(pins=(), drafting=None, capture_sizes=(), engine={}, environment={}, libraries={}),
    A.Arrive(request=0, before_step=0, prompt_tokens=40, sampling=A.Sampling.GREEDY, seed=None),
    A.Arrive(request=1, before_step=1, prompt_tokens=8, sampling=A.Sampling.RANDOM, seed=3),
    A.Arrive(request=2, before_step=1, prompt_tokens=8, sampling=A.Sampling.GREEDY, seed=0),
    A.Boundary(boundary=0, before_step=0),
    A.Step(step=0, spans=(A.Span(request=0, start=0, length=40),), cached={}, preempted=(), launch_tokens=42, accepted={}),
    A.Step(step=1, spans=(A.Span(request=0, start=40, length=6), A.Span(request=1, start=16, length=8)),
           cached={1: 16}, preempted=(2,), launch_tokens=18, accepted={0: 3}),
    A.Finish(request=0, after_step=1, reason="length"),
    A.Close(before_step=2),
]


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: type(r).__name__)
def test_every_record_reads_back(record: A.Record) -> None:
    line = A.write(record)
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    assert A.parse(line) == record


def test_every_kind_is_written() -> None:
    assert {type(r) for r in RECORDS} == set(A.KINDS.values())


def test_no_record_holds_a_clock() -> None:
    held: list[type] = list(A.KINDS.values())
    seen: set[type] = set()
    while held:
        cls = held.pop()
        if cls in seen:
            continue
        seen.add(cls)
        for name, hint in typing.get_type_hints(cls).items():
            assert float not in (typing.get_args(hint) or (hint,)), f"{cls.__name__}.{name} is a float"
            assert not re.search(r"(^t$|time|second|_s$|clock)", name), f"{cls.__name__}.{name} reads like a clock"
            held += [a for a in (typing.get_args(hint) or (hint,)) if dataclasses.is_dataclass(a)]
    assert {A.Device, A.Span} <= seen


def respelled(line: bytes, change: Callable[[dict[str, Any]], Any]) -> bytes:
    doc = json.loads(line)
    change(doc)
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode() + b"\n"


STEP = A.write(RECORDS[7])


@pytest.mark.parametrize("line", [
    b"", b"not json\n", b"[]\n", STEP[:-1], STEP + b"\n", STEP.replace(b",", b", ", 1),
    json.dumps(dict(reversed(json.loads(STEP).items())), separators=(",", ":")).encode() + b"\n",
    respelled(STEP, lambda d: d.update(kind="steps")),
    respelled(STEP, lambda d: d.update(t=1.5)),
    respelled(STEP, lambda d: d.pop("cached")),
    respelled(STEP, lambda d: d.update(step=True)),
    respelled(STEP, lambda d: d.update(step=-1)),
    respelled(STEP, lambda d: d.update(step=1.0)),
    respelled(STEP, lambda d: d.update(cached={"1": 16})),
    respelled(STEP, lambda d: d.update(cached=[[1, 16], [1, 17]])),
    respelled(STEP, lambda d: d["spans"][0].pop("start")),
    respelled(STEP, lambda d: d["spans"][0].update(start=None)),
    respelled(A.write(RECORDS[2]), lambda d: d.update(sampling="beam")),
    respelled(A.write(RECORDS[8]), lambda d: d.update(reason="timeout")),
    respelled(A.write(RECORDS[0]), lambda d: d.update(mode="eager")),
    respelled(A.write(RECORDS[0]), lambda d: d["devices"][0].update(capability=[10])),
    respelled(A.write(RECORDS[0]), lambda d: d["engine"].update(max_num_seqs=1.5)),
], ids=lambda line: line[:40].decode(errors="replace"))
def test_any_other_line_is_refused(line: bytes) -> None:
    with pytest.raises(Refused) as e:
        A.parse(line)
    assert e.value.reason == "advice-malformed", e.value


def test_a_sampling_request_carries_its_seed() -> None:
    with pytest.raises(Refused) as e:
        A.Arrive(request=4, before_step=0, prompt_tokens=1, sampling=A.Sampling.RANDOM, seed=None)
    assert (e.value.reason, e.value.detail) == ("sampling-unseeded", "request 4")
    with pytest.raises(Refused) as e:
        A.parse(respelled(A.write(RECORDS[3]), lambda d: d.update(seed=None)))
    assert e.value.reason == "sampling-unseeded"


def test_its_header_is_served() -> None:
    A.check_served(header(), CONFIGURATION, PINS)
    A.check_served(A.parse(A.write(header())), CONFIGURATION, PINS[:1])


def device(**edit: Any) -> tuple[A.Device, ...]:
    first = header().devices[0]
    return (dataclasses.replace(first, **edit),) + header().devices[1:]


@pytest.mark.parametrize(("edit", "reason"), [
    ({"configuration": "another"}, "setting-mismatch"),
    ({"devices": header().devices[1:]}, "setting-mismatch"),
    ({"devices": device(name="another card")}, "card-mismatch"),
    ({"devices": device(capability=(9, 0))}, "card-mismatch"),
    ({"devices": device(sms=1)}, "card-mismatch"),
    ({"vllm": "0" * 40}, "build-mismatch"),
    ({"libraries": {}}, "build-mismatch"),
    ({"mode": C.Mode.BATCH_INVARIANT}, "setting-mismatch"),
    ({"kv_cache_dtype": "bf16"}, "setting-mismatch"),
    ({"drafting": None}, "setting-mismatch"),
    ({"capture_sizes": ()}, "setting-mismatch"),
    ({"engine": {}}, "setting-mismatch"),
    ({"environment": {}}, "setting-mismatch"),
    ({"pins": PINS[1:]}, "pin-missing"),
])
def test_another_header_is_refused_by_name(edit: dict[str, Any], reason: str) -> None:
    with pytest.raises(Refused) as e:
        A.check_served(header(**edit), CONFIGURATION, PINS)
    assert e.value.reason == reason, e.value


def test_warm_schema_preserves_step_bytes_and_checks_each_nested_value(monkeypatch) -> None:
    def unexpected(cls):
        pytest.fail(f"resolved {cls} again on the recording path")

    A.parse(STEP)
    monkeypatch.setattr(typing, "get_type_hints", unexpected)
    for n in (1, 64, 1024):
        line = respelled(STEP, lambda d: d["spans"][0].update(start=n))
        assert A.write(A.parse(line)) == line
    with pytest.raises(Refused, match="natural number"):
        A.parse(respelled(STEP, lambda d: d["spans"][0].update(start=False)))
    with pytest.raises(Refused, match="fields"):
        A.parse(respelled(STEP, lambda d: d["spans"][0].update(offset=d["spans"][0].pop("start"))))


def test_step_sorting_preserves_runner_order_and_reads_live_values() -> None:
    cached = {10: 8, 2: 4}
    spans = (A.Span(request=10, start=8, length=1), A.Span(request=2, start=4, length=1))
    step = A.Step(step=0, spans=spans, cached=cached, preempted=(), launch_tokens=2, accepted={})
    line = A.write(step)
    assert b'"cached":[[2,4],[10,8]]' in line
    assert A.parse(line) == step
    cached.clear()
    assert b'"cached":[]' in A.write(step)
    with pytest.raises(Refused, match="advice-malformed"):
        A.parse(line.replace(b"[[2,4],[10,8]]", b"[[10,8],[2,4]]"))


def test_device_capability_cannot_silently_drop_a_component() -> None:
    device = dataclasses.replace(header().devices[0], capability=typing.cast(Any, (9, 0, 1)))
    with pytest.raises(ValueError):
        A.write(header(devices=(device,)))
