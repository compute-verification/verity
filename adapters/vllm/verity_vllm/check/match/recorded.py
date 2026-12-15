"""A replayed window's recording on one rank (`pipeline.window_rerun.observe`: the observer's log of the steps it saw and
the operands and results of the steps it kept) read back as the kernel calls the fold names.

`fold_recording` folds the log under the launch's profile, as `call_match.check` folds a capture. A window's recording
has no run header, which the fold reads its requests and its target from, so the caller states them: ``target`` (the
launch's `TargetProfile`, as JSON) and ``requests`` (each request the recorded steps ran, with the token ids it had
before the first of them). The steps began before the log: what they read of earlier ones (a token, the K/V rows of
earlier positions) is carried in (`fold`'s ``carried``), and a Call's values are read from its snapshots. `Recorded.call` is one of a step's Calls, by its Definition and its place among the step's
Calls of it, in the order the engine launched them; `Recorded.io` its operand and result words as the recording holds
them; and `Recorded.evaluate` its Definition evaluated on its operands and held to its results (`call_eval.call_twin`).

An operand that is a registered value (a weight or a buffer of the model) is no value of the Call's: `io` leaves it
out, and `evaluate` reads it of the recording. A Call whose results no device holds (`private`: a long row's mask, its
settings, the rows it selects) produced no value to ask for: it is evaluated where a Call that is asked for reads it.

A step of a full-size model has more tensors than a recording can keep. Such a step is recorded twice: first its log
alone, read here with ``values=False``, where `Recorded.wanted` names what the Calls asked for read of a recording;
then with those views alone kept (`observe.capture`'s ``snapshot_wanted``), read as any recording. `name_calls` and
`read_calls` are those two readings of one step of one rank's recording, each a job another process can run: of each
value the step produced that is asked for (by the id of the call or launch that produced it), `Recorded.produced` says
what the fold makes of the engine's call it was produced under: Calls of Definitions, a gap (a call no Definition
states), a wire (a copy, which a circuit has no gate for) or a call the fold failed on. `Recorded.template` is the
step as a description states it: each of its Calls with its Definition and what each operand reads.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from verity.circuits.refs import Affine, Concat, Grid, Strided

from verity_vllm.check.fold_compare import Values, _component_ranges
from verity_vllm.check.fold_sources import _NP, Snapshot, SnapshotStore, _extent
from verity_vllm.check.match import call_eval
from verity_vllm.observe.events import (
    IDENTITY_ALIAS_OPS,
    DispatchEnter,
    DispatchExit,
    TritonLaunch,
    ViewDesc,
)

__all__ = ["Held", "Recorded", "Unreadable", "fold_recording", "name_calls", "private", "read_calls"]

#: a one-row GEMM of more output rows is evaluated on a sample of this many rows, beside its argmax row
ROWS_OVER, ROWS = 16384, 256


class Unreadable(LookupError):
    """A recording the fold does not read as Calls."""


def private(call: Mapping[str, Any]) -> bool:
    """Whether every result of ``call`` is in fold-private storage (`resolver.scratch_view`): values the kernel keeps to itself,
    which no device view holds and no snapshot has (a long row's mask, its settings and the rows it selects)."""
    views = call["output_views"]
    return bool(views) and all(v is not None and v.alloc < 0 for v in views)


class Held(Values):
    """A recording's values by provenance (`fold_compare.Values`, with no weight source): none of what the recorded steps
    carried in (``carried``, those parameters), and of a Call no device holds a result of (`private`), its Definition's."""

    def __init__(self, res: Any, store: Any, carried: frozenset[int] = frozenset()) -> None:
        super().__init__(res, store, None)
        self.carried, self.computed = carried, {}

    def of_run(self, space: str, idx: int, lo: int, hi: int) -> np.ndarray:
        if space == "p" and idx in self.carried:
            raise LookupError("a value the recorded steps carried in, which no snapshot holds")
        m = self.by_node.get(idx) if space == "n" else None
        if m is not None and private(m):
            return self.returns(m)[lo:hi]
        return super().of_run(space, idx, lo, hi)

    def returns(self, m: dict) -> np.ndarray:
        """The returns of a Call no device holds a result of: its Definition on its operands, each read as a Call's
        operand is (of a recording that kept no values, zeros, its operands read for their views)."""
        if m["node"] not in self.computed:
            from verity.circuits.evaluation import evaluate_batch

            args = call_eval.operands(self.r, self.store, self, m)
            self.computed[m["node"]] = (
                np.zeros(_component_ranges(m)[-1][1], np.uint64) if isinstance(self.store, _Views) else
                np.asarray(evaluate_batch(m["_spec"], *[w.reshape(1, -1) for w in args])).reshape(-1).astype(np.uint64))
        return self.computed[m["node"]]


class Recorded:
    """A folded recording: ``res`` the fold's result with each instance's Definition attached, ``store`` its snapshots,
    ``vals`` its values by provenance and ``registered`` the allocations of the model's weights and buffers."""

    def __init__(self, res: Any, store: Any, vals: Any, registered: frozenset[int] = frozenset(),
                 events: Iterable[Any] = ()) -> None:
        self.res, self.store, self.vals, self.registered = res, store, vals, registered
        self._writes = call_eval.write_events(res)
        self._by_step: dict[int, dict[str, list[dict]]] = {}
        # each call and launch with the engine's call it ran under (the top of its tree), and that one's name
        self._top: dict[int, int] = {}
        self._op: dict[int, str] = {}
        self._step: dict[int, int] = {}
        for e in events:
            if isinstance(e, (DispatchEnter, TritonLaunch)):
                self._top[e.id] = e.id if e.parent is None else self._top.get(e.parent, e.parent)
                self._op[e.id], self._step[e.id] = e.op if isinstance(e, DispatchEnter) else e.fn, e.step
        self._under: dict[int, list[dict]] = {}
        for m in sorted((m for m in res.instances if "const" not in m), key=lambda m: m["event"]):
            self._by_step.setdefault(m["step"], {}).setdefault(m["_spec"].id, []).append(m)
            if not private(m):   # a Call no device holds a result of produced no value of the engine's call
                self._under.setdefault(self._top.get(m["event"], m["event"]), []).append(m)
        report = getattr(res, "report", None)
        self._gaps = {self._top.get(e, e): reason for e, _, reason in getattr(report, "refusals", ())}
        self._failed = {x["event"]: f"{x.get('class')}: {x.get('message')}" for x in getattr(res, "errors", ()) if "event" in x}

    @property
    def steps(self) -> list[int]:
        """The steps the fold read a Call of; the observer numbers the steps it saw from 0."""
        return sorted(self._by_step)

    def call(self, step: int, definition: str, place: int) -> dict:
        """Step ``step``'s Call number ``place`` of the Definition with id ``definition``."""
        calls = self._by_step.get(step, {}).get(definition, [])
        if not 0 <= place < len(calls):
            raise LookupError(f"recorded step {step} ran {len(calls)} calls of {definition}, and call {place} is asked for")
        return calls[place]

    def produced(self, event: int) -> dict[str, Any]:
        """What the fold makes of the engine's call that call or launch ``event`` ran under (``op``, its name), by
        ``kind``: ``call``, with the Calls it folds to (``calls``, in the order the engine launched them); ``gap``, a
        call no Definition states (``why``); ``wire``, a call that computes nothing, a copy or a view; ``unread``, a
        call the fold failed on or the log does not hold (``why``)."""
        top = self._top.get(event)
        if top is None:
            return {"kind": "unread", "op": None, "why": "the log holds no such call"}
        op = self._op[top]
        if top in self._gaps:
            return {"kind": "gap", "op": op, "why": self._gaps[top]}
        if top in self._failed:
            return {"kind": "unread", "op": op, "why": self._failed[top]}
        if calls := self._under.get(top):
            return {"kind": "call", "op": op, "calls": calls}
        return {"kind": "wire", "op": op}

    def template(self, step: int) -> dict[str, Any]:
        """Step ``step`` as a description states it: ``units``, each of its Calls in the order the fold made them, with
        its Definition's id, its site and, for each operand, what it reads (`_sources`): a result of a Call of the
        step by that Call's place among ``units``, a registered value by its place among the weights, an input by its
        name's class, and what an earlier step left as one mark; and ``gaps``, the engine's calls no Definition states,
        counted by name. It holds no value."""
        nodes = sorted((m for m in self.res.instances if m["step"] == step), key=lambda m: m["node"])
        place = {m["node"]: i for i, m in enumerate(nodes)}
        names = [name for name, _ in self.res.params]
        units = [[m["_spec"].id if "_spec" in m else str(m.get("spec")), re.sub(r"t=\d+", "t=N", str(m.get("name"))),
                  [_sources(arg.refs, place, names) for arg in self.res.body.nodes[m["node"]].args]] for m in nodes]
        gaps = Counter(self._op[t] for t in self._gaps if self._step.get(t) == step)
        return {"units": units, "gaps": dict(sorted(gaps.items())),
                "calls": sum(1 for t, s in self._step.items() if s == step and self._top[t] == t),
                "unread": sum(1 for t in self._failed if self._step.get(t) == step)}

    def gap_reasons(self, step: int, most: int = 3) -> dict[str, list[str]]:
        """Why each of step ``step``'s calls that no Definition states is a gap: by the call's name, the fold's
        reasons, at most ``most`` of them, each without its numbers, which name calls and views."""
        why: dict[str, set[str]] = {}
        for t, reason in self._gaps.items():
            if self._step.get(t) == step:
                why.setdefault(self._op[t], set()).add(re.sub(r"\d+", "N", str(reason))[:160])
        return {op: sorted(reasons)[:most] for op, reasons in sorted(why.items())}

    def io(self, call: Mapping[str, Any]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """The Call's operands by their place in its Definition's parameters, without the registered values, and its
        results by return component: each one the recording has a view of, read from the last snapshot before another
        Call writes its allocation. An operand no device holds (`private`: the result of a Call the fold keeps to
        itself) is that Call's Definition on its own operands, read the same way."""
        m = dict(call)
        held = [v is not None and v.alloc in self.registered for v in m["operand_views"]]
        operands = {k: call_eval.operand(self.res, self.store, self.vals, m, k)
                    for k in range(len(self.res.body.nodes[m["node"]].args)) if not (k < len(held) and held[k])}
        comps, views = _component_ranges(m), m["output_views"]
        first = len(comps) - len(views)
        results = {k: call_eval.producer_words(m, self.store, lo, hi, m["node"], self._writes).astype(np.uint64)
                   for k, (lo, hi) in enumerate(comps) if k >= first and views[k - first] is not None}
        return operands, results

    def evaluate(self, call: Mapping[str, Any]) -> dict[str, Any]:
        """The Call's Definition evaluated on its recorded operands against its recorded results (`call_eval.call_twin`:
        ``compared``, ``agree``, ``first_diff``); a wide one-row GEMM on a sample of its rows (`call_eval.gemm_rows_twin`)."""
        from verity.circuits.evaluation import evaluate_batch

        return self._held(call, evaluate_batch)

    def _held(self, call: Mapping[str, Any], evaluate_batch: Any) -> dict[str, Any]:
        m, spec = dict(call), call["_spec"]
        if call_eval.gemm_rows(spec) and spec.bindings["N"] > ROWS_OVER:
            x = call_eval.operand(self.res, self.store, self.vals, m, 0)
            return call_eval.gemm_rows_twin(self.store, m, x, ROWS, 0, evaluate_batch)
        if spec.name == "Embedding":
            tok = call_eval.operand(self.res, self.store, self.vals, m, 0)
            spec, args = call_eval.embedding_operands(self.store, m, tok)
        else:
            args = call_eval.operands(self.res, self.store, self.vals, m)
        got = np.asarray(evaluate_batch(spec, *[w.reshape(1, -1) for w in args])).reshape(-1)
        return call_eval.call_twin(self.store, m, [int(x) for x in got], self._writes)

    def wanted(self, calls: Iterable[Mapping[str, Any]], weights: bool = False) -> dict[int, dict[str, list[list]]]:
        """Of a recording that kept no values (`fold_recording`'s ``values=False``): the views `io` reads of it for
        ``calls``, and with ``weights`` those `evaluate` does, as `observe.capture`'s ``snapshot_wanted`` names them
        ({event: {path: [[offset, shape, strides, dtype]]}}). A recording of the same steps that keeps them holds what
        both read, but for a read that goes by a value, which is named here as zeros have it: the embedding's row,
        and a wide GEMM's argmax row."""
        store = self.store
        if not isinstance(store, _Views):
            raise TypeError("the recording kept its values: what a call reads of it is read from it")
        store.read, store.missed = {}, []
        for call in calls:
            zeros = np.zeros((1, _component_ranges(dict(call))[-1][1]), np.uint64)
            for read in (self.io, *([lambda c, zeros=zeros: self._held(c, lambda spec, *args: zeros)] if weights else [])):
                try:
                    read(call)
                except LookupError as e:   # what this recording has no view of, one with values does not hold either
                    store.missed.append(f"{type(e).__name__}: {e}")
        return {e: {path: [[v.offset, list(v.shape), list(v.strides), v.dtype] for v in views] for path, views in paths.items()}
                for e, paths in store.read.items()}


#: a reference list of more parts is described by its first and last `PARTS // 10` parts
PARTS = 20000


def _parts(refs: Any) -> Iterable[tuple[str, int, int, int, tuple]]:
    """``refs`` (a `verity.circuits` reference list) as its one-level parts: (space, index, base, count, shape) each,
    shape () for a plain run."""
    if isinstance(refs, Affine):
        yield (refs.space, refs.idx, refs.base, refs.count, ())
    elif isinstance(refs, Strided):
        yield (refs.space, refs.idx, refs.base, refs.count, (refs.inner, refs.outer_stride, refs.inner_stride))
    elif isinstance(refs, Grid):
        for space, i, base, e, lv in refs.lanes:
            yield (space, i, base, refs.run * refs.periods, ("grid", refs.run, e, tuple(lv)))
    elif isinstance(refs, Concat):
        ps = refs.parts
        cut = len(ps) > PARTS
        for q in (ps if not cut else [*ps[:PARTS // 10], *ps[-PARTS // 10:]]):
            yield from _parts(q)
        if cut:
            yield ("cut", len(ps), 0, refs.count, ())
    else:   # Explicit: its items as runs
        run: list | None = None
        for space, i, leaf in refs.items:
            if run and run[0] == space and run[1] == i and run[2] + run[3] == leaf:
                run[3] += 1
            else:
                if run:
                    yield (*run, ())
                run = [space, i, leaf, 1]
        if run:
            yield (*run, ())


def _sources(refs: Any, place: Mapping[int, int], names: list[str]) -> list[list]:
    """What an operand reads (`Recorded.template`), a source a part of its references, adjacent equal ones once:
    ``["n", unit, base, count, shape]`` a result of the step's unit ``unit``; ``["w", base, count, shape]`` the
    registered values; ``["p", class, count, shape]`` an input, by its name without its numbers; ``["h"]`` what an
    earlier step left (a result of one, or a value carried in); ``["cut", parts, count]`` parts left out."""
    out: list[list] = []
    for space, idx, base, count, shape in _parts(refs):
        if space == "cut":
            src = ["cut", idx, count]
        elif space == "n":
            src = ["n", place[idx], base, count, list(shape)] if idx in place else ["h"]
        elif names[idx].startswith("carried_"):
            src = ["h"]
        elif names[idx] == "weights":
            src = ["w", base, count, list(shape)]
        else:
            src = ["p", re.sub(r"\d+", "N", names[idx]), count, list(shape)]
        if not (src == ["h"] and out and out[-1] == src):
            out.append(src)
    return out


def _fold(job: Mapping[str, Any], values: bool) -> Recorded:
    return fold_recording(Path(job["directory"]), **job["fold"], steps=[job["step"]], values=values)


def _pick(rec: Recorded, event: int, pick: int) -> tuple[dict[str, Any], dict | None]:
    """What produced ``event``'s value, without its Calls, and of those the one ``pick`` names."""
    got = rec.produced(event)
    calls = got.pop("calls", None)
    if not calls:
        return got, None
    call = calls[pick % len(calls)]
    return {**got, "definition": call["_spec"].id, "of": len(calls)}, call


def name_calls(job: Mapping[str, Any]) -> dict[str, Any]:
    """One step of one rank's recording that kept its log alone, read for the values asked of it. ``job``: the
    recording's ``directory``, `fold_recording`'s arguments (``fold``), the ``step`` (the log's first 0), ``units``
    (each the id of the call that produced a value, with a number that picks one of the Calls it folds to) and
    ``weights`` (`Recorded.wanted`'s); with ``templates``, a directory, the step's template is written there by its
    SHA-256. Returns what produced each (``units``, by the call's id: `Recorded.produced` without the Calls, with the
    picked one's ``definition``), the views a second recording keeps for them (``wanted``), the template's digest and
    counts (``template``) and the seconds the fold took; ``unread`` where the fold reads no Call of the step."""
    t = time.monotonic()
    try:
        rec = _fold(job, False)
    except Unreadable as e:
        return {"unread": str(e), "fold_s": time.monotonic() - t}
    fold_s = time.monotonic() - t
    units, calls = {}, []
    for event, pick in job["units"]:
        units[event], call = _pick(rec, event, pick)
        if call is not None:
            calls.append(call)
    template = rec.template(job["step"])
    text = json.dumps(template, separators=(",", ":")).encode()
    digest = hashlib.sha256(text).hexdigest()
    if job.get("templates"):
        Path(job["templates"]).mkdir(parents=True, exist_ok=True)
        with gzip.open(Path(job["templates"]) / f"{digest}.json.gz", "wb") as f:
            f.write(text)
    return {"units": units, "wanted": rec.wanted(calls, weights=bool(job.get("weights"))),
            "template": {"sha256": digest, "units": len(template["units"]), "gaps": template["gaps"],
                         "calls": template["calls"], "unread": template["unread"], "bytes": len(text),
                         "why": rec.gap_reasons(job["step"])},
            "fold_s": fold_s, "s": time.monotonic() - t}


def read_calls(job: Mapping[str, Any]) -> dict[str, Any]:
    """The same step (`name_calls`' ``job``) of a recording that kept the views named for it: of each of ``units`` a
    Call was picked for, its operands and results (``inputs``, ``outputs``: `Recorded.io`) or why the recording does
    not hold them (``why``), and with ``evaluate`` its Definition held to them (``twin``: `Recorded.evaluate`)."""
    t = time.monotonic()
    try:
        rec = _fold(job, True)
    except Unreadable as e:
        return {"unread": str(e), "fold_s": time.monotonic() - t}
    fold_s = time.monotonic() - t
    units: dict[int, dict[str, Any]] = {}
    for event, pick in job["units"]:
        one, call = _pick(rec, event, pick)
        units[event] = one
        if call is None:
            continue
        try:
            operands, results = rec.io(call)
            if not results:
                raise LookupError("the recording has no view of a result of the call")
            one["inputs"] = {f"operand{i}": x for i, x in operands.items()}
            one["outputs"] = {f"result{i}": x for i, x in results.items()}
        except LookupError as e:
            one["why"] = f"{type(e).__name__}: {e}"
            continue
        if job.get("evaluate"):
            try:
                twin = rec.evaluate(call)
                one["twin"] = {k: twin.get(k) for k in ("compared", "agree", "first_diff", "why")}
            except (LookupError, ValueError, TypeError) as e:
                one["twin"] = {"compared": 0, "agree": None, "why": f"{type(e).__name__}: {str(e)[:200]}"}
    return {"units": units, "fold_s": fold_s, "s": time.monotonic() - t}


class _Views(SnapshotStore):
    """The snapshots of a recording that kept its log alone: each tensor of each call and launch, by the event and the
    path the capture's index would list it under, with no file. One reads as zeros, and ``read`` holds the views read
    of each: {event: {path: [view]}}, and ``missed`` what a read asked for that the recording has no view of."""

    def __init__(self, events: Iterable[Any]) -> None:
        self.root, self.meta, self.skipped = Path(), {}, []
        self.read: dict[int, dict[str, list[ViewDesc]]] = {}
        self.missed: list[str] = []
        self._file([Snapshot(e, path, v, Path(), lo=_extent(v)[0]) for e, path, v in _tensors(events) if v.numel])

    def extract(self, s: Snapshot, view: ViewDesc) -> np.ndarray:
        views = self.read.setdefault(s.event, {}).setdefault(s.arg, [])
        if view not in views:
            views.append(view)
        return np.zeros(view.numel, _NP[view.dtype])


def _tensors(events: Iterable[Any]) -> Iterable[tuple[int, str, ViewDesc]]:
    """Each tensor the capture's snapshots hook is handed (`observe.capture.Capture._after_call`, `_after_launch`) of
    the calls and launches of ``events``: the event's id, the tensor's path there and its view."""
    def under(path: str, x: Any) -> Iterable[tuple[str, ViewDesc]]:
        if isinstance(x, ViewDesc):
            yield path, x
        elif isinstance(x, list):
            for i, v in enumerate(x):
                yield from under(f"{path}[{i}]", v)

    alias: set[int] = set()
    for e in events:
        if isinstance(e, DispatchEnter):
            if e.op in IDENTITY_ALIAS_OPS:
                alias.add(e.id)
                continue
            found = [*under("args", e.args), *(t for k, x in e.kwargs.items() for t in under(f"kwargs.{k}", x))]
        elif isinstance(e, DispatchExit) and e.id not in alias:
            found = list(under("outs", e.outs))
        elif isinstance(e, TritonLaunch):
            found = [(f"args.{k}", x) for k, x in e.args.items() if isinstance(x, ViewDesc)]
        else:
            continue
        for path, view in found:
            yield e.id, path, view


def fold_recording(directory: Path, *, role: str, hf_config: Mapping[str, Any], world: int, rank: int = 0,
                   kv_cache_dtype: str = "auto", repo: str | None = None, revision: str | None = None,
                   target: Mapping[str, Any] | None = None, requests: Iterable[Mapping[str, Any]] = (),
                   steps: Iterable[int] | None = None, values: bool = True, speculative: int = 0) -> Recorded:
    """The recording in ``directory`` folded under the profile of rank ``rank`` of a ``world``-way engine of
    ``hf_config``: every step its log holds, or ``steps`` of them alone, the log's first step 0 (the steps whose
    values the recording kept; of another step the fold then reads its allocations only). Refused (`Unreadable`)
    where the fold reads no Call of it. ``values=False`` reads a recording that kept its log alone: its Calls, and
    what each reads (`Recorded.wanted`). A recording with no run header of its own is read under
    one made of these arguments (each of ``requests`` with its seed and how it samples, where it states them: greedy
    when every one states a temperature of 0) and of what the rank's model attested beside the log
    (`kernel_readback.BACKENDS`), and of ``speculative``, the tokens the engine drafts a step."""
    from verity_vllm.check import fold_compare
    from verity_vllm.check.fold_compare import _attach_specs
    from verity_vllm.observe.events import (
        SCHEMA,
        Note,
        Root,
        RunHeader,
        StorageAlloc,
        StorageFree,
    )
    from verity_vllm.observe.fold.fold import FoldError, fold
    from verity_vllm.observe.fold.profiles.generic import build_profile
    from verity_vllm.observe.log import read_log, split_steps
    from verity_vllm.program.frontend import kernel_readback

    for dt in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"):
        fold_compare._NP.setdefault(dt, np.uint8)
    directory = Path(directory)
    events = list(read_log(directory / "log.jsonl.gz"))
    if steps is not None:
        keep, between = frozenset(steps), (StorageAlloc, StorageFree, Root, Note)
        events = [e for pre, step in split_steps(events)
                  for e in (*pre, *(step if step and step[0].step in keep else (x for x in step if isinstance(x, between))))]
    if not any(isinstance(e, RunHeader) for e in events):
        asked = [{"request_id": r["request_id"], "prompt_token_ids": list(r["prompt_token_ids"]),
                  **{k: r[k] for k in ("seed", "temperature", "top_p", "top_k") if r.get(k) is not None}} for r in requests]
        # greedy is a fact of every request's own temperature; one that states none is not taken as greedy
        greedy = bool(asked) and all(r.get("temperature") == 0.0 for r in asked)
        workload = {"requests": asked, "sampling": {"greedy": greedy, **({"temperature": 0.0} if greedy else {})}}
        attested = directory / kernel_readback.BACKENDS
        profile = {"cache": {"kv_cache_dtype": kv_cache_dtype}, **({"target": dict(target)} if target else {}),
                   **({"backends": json.loads(attested.read_text())} if attested.is_file() else {}),
                   **({"speculative": {"num_speculative_tokens": int(speculative)}} if speculative else {})}
        notes = {"tp2": {"rank": rank, "world_size": world}} if world > 1 else {}
        events.insert(0, RunHeader(SCHEMA, "", "", profile, {"repo": repo, "revision": revision}, workload, notes))
    made = build_profile(role, world, hf_config=dict(hf_config), repo=repo, revision=revision, kv_cache_dtype=kv_cache_dtype)
    try:
        res = fold(events, made, strict=False, with_program=False, check_widths=False, carried=True)
    except FoldError as e:
        raise Unreadable(f"the fold does not read {directory}: {e}") from e
    _attach_specs(res)
    store = SnapshotStore(directory) if values else _Views(events)
    registered = frozenset(e.view.alloc for e in events if isinstance(e, Root) and e.role in ("weight", "buffer"))
    carried = frozenset(i for i, (name, _) in enumerate(res.params) if name.startswith("carried_"))
    recorded = Recorded(res, store, Held(res, store, carried), registered, events)
    if not recorded.steps:
        errors = list(getattr(res, "errors", ()))
        raise Unreadable(f"the fold reads no Call of {directory}: {len(errors)} errors, the first "
                         f"{[str(e)[:200] for e in errors[:3]]}")
    return recorded
