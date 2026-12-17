"""Of one recorded step, the bytes that hold request values its record does not state.

`Flow` is the log's alone, and `Recorded.template` reads it: a Call's results are request values, and so is what a
call handed any of them writes; a call none of whose tensors holds one writes none, and what it writes holds none after
it. The token rows and positions are the record's, and so are the sampled ids, whatever call stores them."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from functools import cache
from typing import Any

from verity_vllm.check.fold_sources import _extent
from verity_vllm.engine.profiles.family_facts import KERNEL_FACTS
from verity_vllm.observe.events import (
    DTYPE_BYTES,
    DispatchEnter,
    TritonLaunch,
    ViewDesc,
)

__all__ = ["Flow", "Spans", "flow", "span", "written"]

#: the calls that gather rows of their first argument at the rows the others name
GATHERS = frozenset({"aten.index", "aten.index_select", "aten.gather", "aten.take"})


def span(v: ViewDesc) -> tuple[int, int, int]:
    """The bytes a view spans, as the digests hash them: its allocation, its first byte and how many."""
    size = DTYPE_BYTES[v.dtype]
    lo, hi = _extent(v)
    return v.alloc, lo * size, (hi - lo) * size if v.numel else 0


def _within(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    return a[0] == b[0] and b[1] <= a[1] and a[1] + a[2] <= b[1] + b[2]


class Spans:
    """Byte ranges, by allocation, merged where they meet."""

    def __init__(self) -> None:
        self._lo: dict[int, list[int]] = {}
        self._hi: dict[int, list[int]] = {}

    def add(self, s: tuple[int, int, int]) -> None:
        alloc, lo, n = s
        if n <= 0:
            return
        hi = lo + n
        los, his = self._lo.setdefault(alloc, []), self._hi.setdefault(alloc, [])
        i, j = bisect_left(his, lo), bisect_right(los, hi)
        if i < j:
            lo, hi = min(lo, los[i]), max(hi, his[j - 1])
        los[i:j], his[i:j] = [lo], [hi]

    def remove(self, s: tuple[int, int, int]) -> None:
        alloc, lo, n = s
        los, his = self._lo.get(alloc), self._hi.get(alloc)
        if not los or n <= 0:
            return
        hi = lo + n
        i, j = bisect_right(his, lo), bisect_left(los, hi)
        if i >= j:
            return
        keep = ([(los[i], lo)] if los[i] < lo else []) + ([(hi, his[j - 1])] if his[j - 1] > hi else [])
        los[i:j], his[i:j] = [a for a, _ in keep], [b for _, b in keep]

    def overlaps(self, s: tuple[int, int, int]) -> bool:
        alloc, lo, n = s
        his = self._hi.get(alloc)
        if not his or n <= 0:
            return False
        i = bisect_right(his, lo)
        return i < len(his) and self._lo[alloc][i] < lo + n


def _base(op: str) -> str:
    return op.rsplit(".", 1)[0] if op.count(".") >= 2 else op


@cache
def _mutated(schema: str) -> frozenset[str]:
    """The places (``args[i]``, ``kwargs.name``) an op's schema marks written (``Tensor(a!)``)."""
    inner = schema[schema.find("(") + 1:schema.rfind(") ->")] if ") ->" in schema else ""
    out: set[str] = set()
    depth, part, parts = 0, "", []
    for ch in inner:
        depth += 1 if ch in "([" else -1 if ch in ")]" else 0
        if ch == "," and depth == 0:
            parts.append(part)
            part = ""
        else:
            part += ch
    parts.append(part)
    place = 0
    for p in (x.strip() for x in parts if x.strip()):
        if p == "*":
            place = -1
            continue
        if "!" in p.split(" ")[0]:
            name = p.split(" ")[-1].split("=")[0]
            out.add(f"kwargs.{name}")
            if place >= 0:
                out.add(f"args[{place}]")
        if place >= 0:
            place += 1
    return frozenset(out)


def written(rec: Any, event: int) -> list[str]:
    """The paths of the tensors a call or launch writes: what it returns, what its schema marks written (else the
    first argument of an op named in place), and of a launch those its kernel's fact names (`KERNEL_FACTS`'s
    ``writes``), else every one."""
    call, views = rec.calls.get(event), rec.views_of.get(event, {})
    if isinstance(call, TritonLaunch):
        writes = KERNEL_FACTS.get(call.fn, {}).get("writes")
        return [p for p in views if writes is None or p in writes]
    if isinstance(call, DispatchEnter):
        marks = _mutated(call.schema) if call.schema else frozenset({"args[0]"} if _base(call.op).endswith("_") else ())
        return [p for p in views if p.startswith("outs") or any(p == m or p.startswith(m + "[") for m in marks)]
    return [p for p in views if p.startswith("outs")]


def _fold_writes(rec: Any, step: int) -> list[tuple[int, tuple[int, int, int]]]:
    return sorted((int(a["event"]), span(a["view"])) for a in getattr(rec.res, "accesses", ())
                  if a.get("step") == step and a.get("kind") == "write" and a.get("view") is not None
                  and a.get("event") is not None)


def _tie(rec: Any, step: int) -> tuple[int, int, int] | None:
    sample = rec.samples.get(step)
    view = getattr(sample, "sampled_view", None)
    return span(view) if view is not None and view.numel else None


class Flow:
    """Of one step: which calls are handed request values (``from_values``), which of those gather rows of them at
    rows that are none (``gathers``), and each span a call is handed after each call (`read_later`)."""

    def __init__(self, rec: Any, step: int) -> None:
        by_event: dict[int, list[tuple[str, tuple[int, int, int]]]] = {}
        self._reads: dict[int, list[tuple[int, int, int]]] = {}
        for (e, p), v in sorted(((k, v) for k, v in rec._views.items() if rec._step.get(k[0]) == step and v.numel),
                                key=lambda kv: kv[0][0]):
            s = span(v)
            by_event.setdefault(e, []).append((p, s))
            if not p.startswith("outs"):
                self._reads.setdefault(s[0], []).append((e, s[1], s[1] + s[2]))
        self._events = {a: [e for e, _, _ in r] for a, r in self._reads.items()}
        self._written: dict[int, list[tuple[int, int, int]]] = {}
        for e, views in by_event.items():
            paths = set(written(rec, e))
            self._written[e] = [s for p, s in views if p in paths]
        tie, writes = _tie(rec, step), _fold_writes(rec, step)
        resolved = getattr(rec.res, "resolved", {})
        self.from_values: set[int] = set()
        self.gathers: set[int] = set()
        values, at = Spans(), 0
        for e in sorted(by_event):
            while at < len(writes) and writes[at][0] < e:
                s = writes[at][1]
                (values.remove if tie is not None and _within(s, tie) else values.add)(s)
                at += 1
            part = resolved.get(e, {})
            if part.get("as") == "compute" or "allocation" in str(part.get("hint") or ""):
                continue
            hit = [p for p, s in by_event[e] if not p.startswith("outs") and values.overlaps(s)]
            if hit:
                self.from_values.add(e)
                if _base(rec._op.get(e, "")) in GATHERS and hit == ["args[0]"]:
                    self.gathers.add(e)
            for s in self._written[e]:
                (values.add if hit and not (tie is not None and _within(s, tie)) else values.remove)(s)

    def read_later(self, event: int, where: tuple[int, int, int], which: Callable[[int], bool] | None = None) -> int | None:
        """The first later call of the step (of those ``which`` admits) handed bytes of ``where``, None where none is."""
        reads = self._reads.get(where[0], ())
        for e, lo, hi in reads[bisect_right(self._events.get(where[0], ()), event):]:
            if lo < where[1] + where[2] and where[1] < hi and (which is None or which(e)):
                return e
        return None

    def read_by_some(self, event: int) -> bool:
        """Whether a later call of the step is handed bytes ``event`` writes."""
        return any(self.read_later(event, s) is not None for s in self._written.get(event, ()))


def flow(rec: Any, step: int) -> Flow:
    flows = rec.__dict__.setdefault("_flows", {})
    if step not in flows:
        flows[step] = Flow(rec, step)
    return flows[step]
