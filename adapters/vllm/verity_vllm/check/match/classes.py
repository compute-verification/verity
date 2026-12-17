"""What a value of a recorded step is, by what the fold's own resolution makes of the call that produced it
(`FoldResult.resolved`), and what holds it, for a value no Call of the call it was produced under answers
(`Recorded.produced`'s ``wire``). `value_class` names one ``kind``:

- ``wire``: an alias (a view of its input's storage) or a move of equal width; it computes nothing, so it is held to
  its source's digest (`Recorded.source`), and a source outside the step is no hold;
- ``constant``: an allocation or a fill whose bytes are a function of the call's own scalar arguments (``zeros``,
  ``full``, ``fill_`` with a number the log holds): held to the digest of those bytes, computed here (``digest``), where
  its view spans them alone;
- ``metadata``: an integer value the transparent integer rule admits, by ``of``: ``the record``, bytes computed from
  the step's record alone (held to the record's fields, ``digests``, where the value is one of them whole; else not
  held), or ``read by none``, bytes no later call of the step is handed; one computed from request values (token ids,
  sampled ids, a Call's results) is a ``gap``, which no Definition states;
- ``call``, ``as`` ``staged``: a value a compute pattern stages for a later Call that computes it itself (the top-p
  split's statistics, an index conversion), answered by the first later Call of the step that is handed its bytes
  (``calls``); with none, ``staged`` alone, not held;
- ``moved``: a move across widths or dtypes (a token move between int64 and int32, an exact widening), which no digest
  holds;
- ``alloc``: an allocation whose bytes no call wrote;
- ``gap`` or ``unread``, as `Recorded.produced` says.

A value is computed from request values where its call is handed bytes the fold wrote in the step (the token rows,
a Call's results, a move's copy of either) or bytes such a call produced before it: the step's integer calls, in the
log's order, carry it from what they are handed to what they produce; an allocation reads no bytes of what it is
handed."""
from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from verity_vllm.check.fold_sources import _extent
from verity_vllm.observe.events import DTYPE_BYTES, DispatchEnter, ViewDesc

__all__ = ["CONSTANT_OPS", "constant_bytes", "metadata_gaps", "span", "value_class"]

#: the calls whose bytes are a function of their scalar arguments, by the op's base name: where the fill value is
#: (a number, or the argument's place among the positional ones, else its keyword)
CONSTANT_OPS: dict[str, Any] = {
    "aten.zeros": 0, "aten.zeros_like": 0, "aten.new_zeros": 0, "aten.zero_": 0,
    "aten.ones": 1, "aten.ones_like": 1, "aten.new_ones": 1,
    "aten.full": (1, "fill_value"), "aten.full_like": (1, "fill_value"), "aten.new_full": (2, "fill_value"),
    "aten.fill_": (1, "value"), "aten.fill": (1, "value"), "aten.scalar_tensor": (0, "s"),
}
_INT = {"int8": "<i1", "uint8": "<u1", "int16": "<i2", "int32": "<i4", "uint32": "<u4", "int64": "<i8", "uint64": "<u8"}
_FLOAT = {"float16": "<f2", "float32": "<f4", "float64": "<f8"}


def _base(op: str) -> str:
    return op.rsplit(".", 1)[0] if op.count(".") >= 2 else op


def span(v: ViewDesc) -> tuple[int, int, int]:
    """The bytes a view spans, as the digests hash them: its allocation, its first byte and how many."""
    size = DTYPE_BYTES[v.dtype]
    lo, hi = _extent(v)
    return v.alloc, lo * size, (hi - lo) * size if v.numel else 0


def _overlaps(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    return a[0] == b[0] and a[1] < b[1] + b[2] and b[1] < a[1] + a[2]


class _Spans:
    """A union of byte spans, by allocation: a step writes millions, and a call is asked whether it reads any of them."""

    def __init__(self) -> None:
        self.by: dict[int, tuple[list[int], list[int]]] = {}

    def add(self, s: tuple[int, int, int]) -> None:
        alloc, lo, n = s
        if n <= 0:
            return
        hi = lo + n
        los, his = self.by.setdefault(alloc, ([], []))
        i, j = bisect_left(his, lo), bisect_right(los, hi)
        if i < j:
            lo, hi = min(lo, los[i]), max(hi, his[j - 1])
        los[i:j], his[i:j] = [lo], [hi]

    def overlaps(self, s: tuple[int, int, int]) -> bool:
        alloc, lo, n = s
        los, his = self.by.get(alloc, ((), ()))
        i = bisect_right(his, lo)
        return i < len(los) and los[i] < lo + n


def constant_bytes(value: Any, dtype: str) -> bytes | None:
    """One element of ``dtype`` holding ``value``, as the device stores it; None for a value or dtype it can't state."""
    if isinstance(value, bool) or dtype == "bool":
        return bytes([int(bool(value))]) if isinstance(value, (bool, int, float)) else None
    if not isinstance(value, (int, float)):
        return None
    if dtype in _INT:
        return np.array(int(value), _INT[dtype]).tobytes() if float(value) == int(value) else None
    if dtype in _FLOAT:
        return np.array(value, _FLOAT[dtype]).tobytes()
    if dtype == "bfloat16":
        bits = int(np.array(value, "<f4").view("<u4"))
        if (bits & 0x7F800000) == 0x7F800000 and bits & 0x7FFFFF:
            return None
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        return np.array(bits & 0xFFFF, "<u2").tobytes()
    return None


def _digest(element: bytes, count: int) -> str:
    h = hashlib.sha512()
    chunk = element * max(1, min(count, (1 << 20) // max(1, len(element))))
    left = count
    while left > 0:
        n = min(left, len(chunk) // len(element))
        h.update(chunk[:n * len(element)])
        left -= n
    return h.hexdigest()


def _whole(view: ViewDesc) -> bool:
    """Whether ``view``'s bytes, as the digests hash them, are its elements alone."""
    return span(view)[2] == view.numel * DTYPE_BYTES[view.dtype]


def _constant(rec: Any, event: int, path: str) -> dict[str, Any]:
    call, view = rec.calls.get(event), rec._views.get((event, path))
    if not isinstance(call, DispatchEnter) or view is None:
        return {"kind": "constant", "why": "a constant whose call or tensor the log does not hold"}
    how = CONSTANT_OPS.get(_base(call.op))
    if isinstance(how, tuple):
        at, name = how
        value = call.args[at] if at < len(call.args) else call.kwargs.get(name)
    else:
        value = how
    element = constant_bytes(value, view.dtype)
    if element is None:
        return {"kind": "constant", "why": f"a fill of {view.dtype} by a value the log does not state as a number"}
    if not _whole(view):
        return {"kind": "constant", "why": "a fill of a view whose bytes are not its elements alone"}
    return {"kind": "constant", "digest": _digest(element, view.numel)}


class _Flow:
    """Of one step: each span a call is handed after each call (to tell what a later call reads), and the spans that
    hold request values as each call is reached (`value_class`'s module docstring)."""

    def __init__(self, rec: Any, step: int) -> None:
        self.order: list[tuple[int, str, tuple[int, int, int]]] = [
            (e, p, span(v)) for (e, p), v in rec._views.items() if rec._step.get(e) == step and v.numel]
        written = sorted(((-1 if a.get("kind") == "token" else int(a.get("event") or -1)), span(a["view"]))
                         for a in getattr(rec.res, "accesses", ())
                         if a.get("step") == step and a.get("kind") in ("write", "token") and a.get("view") is not None)
        by_event: dict[int, list[tuple[str, tuple[int, int, int]]]] = {}
        for e, p, s in self.order:
            by_event.setdefault(e, []).append((p, s))
        produced = _Spans()
        self.from_values: set[int] = set()
        at = 0
        for e in sorted(by_event):
            while at < len(written) and written[at][0] < e:
                produced.add(written[at][1])
                at += 1
            part = getattr(rec.res, "resolved", {}).get(e, {})
            if part.get("as") == "compute" or "allocation" in str(part.get("hint") or ""):
                continue
            views = by_event[e]
            if any(produced.overlaps(s) for p, s in views if not p.startswith("outs")):
                self.from_values.add(e)
                for p, s in views:
                    if p.startswith("outs") or not isinstance(rec.calls.get(e), DispatchEnter) or _base(rec._op.get(e, "")).endswith("_"):
                        produced.add(s)

    def read_later(self, event: int, where: tuple[int, int, int], which: Any = None) -> int | None:
        """The first later call of the step (of those ``which`` admits) handed bytes of ``where``, None where none is."""
        return next((e for e, p, s in self.order if e > event and not p.startswith("outs") and _overlaps(s, where)
                     and (which is None or which(e))), None)


def _flow(rec: Any, step: int) -> _Flow:
    flows = rec.__dict__.setdefault("_flows", {})
    if step not in flows:
        flows[step] = _Flow(rec, step)
    return flows[step]


def _record_bytes(rec: Any, view: ViewDesc, step: int) -> list[str]:
    """The digests of the bytes of the step's record's fields that ``view`` could hold whole: its positions, its slot
    mapping and its logits rows' token rows, each as ``view``'s integers where it has as many of them."""
    start = rec.starts.get(step)
    if start is None or view.dtype not in _INT or not _whole(view):
        return []
    fields = (start.positions, start.slot_mapping, start.logits_indices)
    return list(dict.fromkeys(hashlib.sha512(np.asarray(values, _INT[view.dtype]).tobytes()).hexdigest()
                              for values in fields if len(values) == view.numel))


def _integer(resolved: Mapping[str, Any], op: str) -> bool:
    """Whether a call is one the transparent integer rule admits, and neither a constant nor a copy."""
    hint = str(resolved.get("hint") or "")
    return (resolved.get("as") == "noop" and str(resolved.get("pattern") or "").startswith("transparent.")
            and "integer metadata" in hint and "copy" not in hint and op not in CONSTANT_OPS)


def metadata_gaps(rec: Any, step: int) -> Counter:
    """Of step ``step``, the engine's calls that run an integer call computed from request values (`value_class`'s
    ``gap`` of ``as`` ``metadata``), counted by name, as `Recorded.template`'s ``gaps`` counts them."""
    flow = _flow(rec, step)
    tops = {rec._top.get(e, e) for e in flow.from_values
            if _integer(getattr(rec.res, "resolved", {}).get(e, {}), _base(rec._op.get(e, ""))) and rec.produced(e)["kind"] == "wire"}
    return Counter(rec._op[t] for t in tops)


def value_class(rec: Any, event: int, path: str, records: Iterable[tuple[int, str]] = ()) -> dict[str, Any]:
    """What the value ``event`` produced at ``path`` is and what holds it (the module's docstring), of a call
    `Recorded.produced` names a ``wire``: ``kind``, ``as`` (the resolution's part) and what the kind holds it by."""
    top = rec._top.get(event, event)
    parts = getattr(rec.res, "resolved", {})
    resolved: Mapping[str, Any] = parts.get(event, parts.get(top, {}))
    effect, hint, pattern = resolved.get("as"), str(resolved.get("hint") or ""), str(resolved.get("pattern") or "")
    view, step = rec._views.get((event, path)), rec._step.get(event)
    op = _base(rec._op.get(event, ""))
    if effect == "compute":
        return {"kind": "unread", "as": "compute", "why": "a part of a Compute whose Calls hold no device result"}
    if effect == "group":
        return {"kind": "unread", "as": "group", "why": "a call of a group that no part of it consumed"}
    if effect in (None, "unsupported"):
        return {"kind": "gap", "as": str(effect), "why": "a call the fold did not resolve"}
    if effect == "alias" or (effect == "move" and not resolved.get("token")):
        return {"kind": "wire", "as": effect, "source": rec.source(event, path, records)}
    if effect == "move" or "widening" in hint:
        return {"kind": "moved", "as": effect, "why": "a move across widths or dtypes, which no digest holds"}
    if op in CONSTANT_OPS and view is not None:
        return {"as": effect, **_constant(rec, event, path)}
    if effect == "alloc":
        return {"kind": "alloc", "as": effect, "why": "an allocation whose bytes no call wrote"}
    if view is None:
        return {"kind": "unread", "as": effect, "why": "the log names no tensor of the call at the value's path"}
    at = span(view)
    flow = _flow(rec, step)
    if pattern and not pattern.startswith("transparent."):
        later = flow.read_later(event, at, lambda e: rec.produced(e)["kind"] == "call")
        if later is not None:
            return {"kind": "call", "as": "staged", "calls": rec.produced(later)["calls"]}
        return {"kind": "staged", "as": effect, "why": "staged for a Call, and no later Call of the step is handed it"}
    if "integer metadata copy" in hint:
        if len({v.dtype for v in rec.views_of.get(event, {}).values()}) > 1:
            return {"kind": "moved", "as": "move", "why": "a move across widths or dtypes, which no digest holds"}
        return {"kind": "wire", "as": "move", "source": rec.source(event, path, records)}
    if event in flow.from_values and _integer(resolved, op):
        return {"kind": "gap", "as": "metadata", "why": "an integer computed from request values, which no Definition states"}
    if flow.read_later(event, at) is None:
        return {"kind": "metadata", "of": "read by none", "why": "integer metadata no later call of the step is handed"}
    held = _record_bytes(rec, view, step)
    if held:
        return {"kind": "metadata", "of": "the record", "digests": held}
    return {"kind": "metadata", "of": "the record", "why": "integer metadata of the step's record that is none of its fields"}
