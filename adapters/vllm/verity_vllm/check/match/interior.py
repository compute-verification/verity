"""An interior's records read back, a replay's digests (`observe.digests`: its index and its rows) by step: a step's
place, a record as two replays are held to it, the records a wire's source is looked for among, a wire held to its
source (`recorded.Recorded.source`), and how many of a step's values two replays hashed apart."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["held_value", "held_wire", "records_of", "step_of", "unstable", "value_of"]


def step_of(index: Mapping[str, Any], step: int) -> Mapping[str, Any]:
    """Step ``step`` of a replay's digests, which hashed it."""
    at = next((x for x in index["steps"] if x["step"] == step), None)
    if at is None:
        raise RuntimeError(f"a replay that was to hash step {step} of its block hashed {[x['step'] for x in index['steps']]}")
    return at


def value_of(index: Mapping[str, Any], step: Mapping[str, Any], row: Any) -> tuple[int, str, int, int, bytes]:
    """A record of step ``step`` of an interior (`observe.digests.DIGEST`) under its index: the call's place among
    its step's calls, the path, the kind, the bytes and the digest."""
    return (int(row["event"]) - step["first"], index["paths"][int(row["path"])], int(row["kind"]), int(row["nbytes"]),
            row["digest"].tobytes())


def records_of(index: Mapping[str, Any], rows: Any, step: int) -> list[tuple[int, str]]:
    """Step ``step``'s records of a replay's digests, each the id of the call that produced the value and its path."""
    at = step_of(index, step)
    return [(int(r["event"]), index["paths"][int(r["path"])]) for r in rows[at["at"]:at["at"] + at["n"]]]


def held_wire(source: Mapping[str, Any] | None, value: tuple[int, str, int, int, bytes],
              interior: tuple[Mapping[str, Any], Any], first: int, step: int) -> dict[str, Any]:
    """A wire's value (``value``, `value_of`'s of the interior) held to its source (`check.match.recorded.Recorded.source`,
    whose call ids are those of the replay whose step ``step`` begins at call ``first``): ``of`` what it is, and
    for a value of the step ``same``, whether the interior hashed the two alike, or ``why`` it is not held. Of a
    source that is one of several, the value is held where the interior hashed it as one of them and differs where it
    hashed every one of them otherwise; where none is a value of the step, it is as the first is; else it is not held."""
    if source is None:
        return {"of": None, "why": "the fold named no source"}
    if source["of"] == "one of":
        held = [held_wire(one, value, interior, first, step) for one in source["sources"]]
        if any(h.get("same") for h in held):
            return {"of": "step", "same": True}
        if all(h.get("same") is False for h in held):
            return {"of": "step", "same": False}
        if all(h["of"] in ("weight", "before") for h in held):
            return held[0]
        return next((h for h in held if h["of"] is None or "why" in h),
                    {"of": None, "why": "a value unlike its sources of the step, whose other source is outside it"})
    if source["of"] != "step":
        return dict(source)
    index, rows = interior
    at = step_of(index, step)
    place = int(source["event"]) - first
    got = next((value_of(index, at, r) for r in rows[at["at"]:at["at"] + at["n"]]
                if int(r["event"]) - at["first"] == place and index["paths"][int(r["path"])] == source["path"]), None)
    if got is None:
        return {"of": None, "why": "the interior holds no value at the source's place"}
    if value[2] or got[2]:
        return {"of": "step", "why": "a value without its digest" if value[2] else "a source without its digest"}
    return {"of": "step", "same": got[4] == value[4]}


def held_value(found: Mapping[str, Any] | None, value: tuple[int, str, int, int, bytes],
               interior: tuple[Mapping[str, Any], Any], first: int, step: int) -> dict[str, Any]:
    """A value a wire produced (`check.match.classes.value_class`'s ``found`` of it, ``value`` as `held_wire` has it)
    held to what its class holds it by: ``kind`` and ``as``; a wire's ``source`` (`held_wire`); a constant's bytes, or
    one of the record's fields, as ``held``'s ``same``, whether the interior hashed the value as them; else ``why`` it is
    not held."""
    if found is None:
        return {"kind": "unread", "why": "no class named for the value"}
    out = {k: found[k] for k in ("kind", "as", "of", "why") if k in found}
    if found["kind"] == "wire":
        out["source"] = held_wire(found.get("source"), value, interior, first, step)
    elif "digest" in found or "digests" in found:
        out["held"] = {"same": value[4] in {bytes.fromhex(d) for d in found.get("digests", [found.get("digest")])}}
    return out


def unstable(interior: tuple[Mapping[str, Any], Any], again: tuple[Mapping[str, Any], Any], step: int) -> int:
    """How many of step ``step``'s values a second replay hashed otherwise than the interior has them (all of them,
    where it lists other calls)."""
    (index, rows), (index2, rows2) = interior, again
    a = step_of(index, step)
    b = next((x for x in index2["steps"] if x["step"] == step), None)
    if b is None or a["n"] != b["n"] or a["signature"] != b["signature"]:
        return a["n"]
    return sum(value_of(index, a, x) != value_of(index2, b, y)
               for x, y in zip(rows[a["at"]:a["at"] + a["n"]], rows2[b["at"]:b["at"] + b["n"]]))
