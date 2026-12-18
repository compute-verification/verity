"""An epoch's record as the adapter keeps it, and its own blocks' values read back from it (`EpochRecord`).

The record is a directory another process writes too: the serving engine core writes its advice, the request values
beside it and the K/V cache at each boundary there (`recorder.epoch_plugin`), and the record compiles the advice into the
description beside it (`Compiled`, `compiler.epoch_circuit`), in the caller's process and never on the engine's thread.
Of the two logs, `recorder.epoch_plugin.ADVICE` is the advice, charged at its length; `recorder.epoch_plugin.VALUES` is
values, which enter a block through its ports and are never advice (`recorder.step_trace.split`). The record joins the
two (`recorder.step_trace.joined`); an epoch recorded as one log, without `VALUES`, holds the values in the advice's
records.

Its blocks are two kinds. A stage-one block (`StageOne`) is the engine steps between two boundaries, and its values come
from storage: in, the K/V cache at its first boundary (the cache's index, and for each cached block the boundary whose
pages hold its rows), the requests open there (each with its prompt, its sampling, the tokens it has emitted and its
sampler's state) and the requests that arrive in it; out, the K/V pages it wrote, the cache's index at its last
boundary, the tokens it emitted and the requests open there.

A stage-one block's interior (`EpochRecord.interior`) is what its steps computed on each rank: of each step, every value
its calls produced, in order, each by its SHA-512, from a replay of the block on a second engine
(`replay.window_rerun`) whose observer hashes each value and keeps none (`replay.capture`'s digests). A replay whose
tokens or whose K/V at the last boundary are not the served ones is refused. Before the first replay of a block that a
second engine records, it runs the block once unobserved, so each replay starts where a run of the block left the
engine.

A call block (`StageTwo`) is one call of the description: on one rank, one unit of one template. The description's step
record that holds the unit says which stage-one block holds it, and `calls` lists a block's calls with why the
description states none of some (a template of no Definition, a step it states no wires for). A stated call's values,
its operands and results in its Definition's port order, come from two more replays of its stage-one block: one logs the
steps that hold the asked calls, which `replay.recorded` folds to Calls of Definitions (`name_calls`), and one keeps the
views those Calls read (`read_calls`). Unit i of a template in a step is the step's Call i of the template's Definition
at the rank, in launch order, of a fold whose units at the step are the ones the description's wires expand to. Both
replays hash the steps they log, and one that numbers a step's calls otherwise than the other is refused.
`EpochRecord.supply` supplies every block asked for or raises `Unsupplied`, naming each it cannot supply and why.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verity_vllm.compiler.epoch_circuit import Compiler, Description
from verity_vllm.compiler.epoch_circuit import read as read_description
from verity_vllm.compiler.phi import Phi
from verity_vllm.compiler.wiring import digest, first_difference
from verity_vllm.recorder import epoch_plugin as plugin
from verity_vllm.recorder.epoch_log import Log
from verity_vllm.recorder.step_trace import record_line, split
from verity_vllm.replay import served_block as S
from verity_vllm.replay.fold.processes import alive, bounded

__all__ = ["INTERIOR", "KEPT", "LOGGED", "RECORDED", "TEMPLATES", "WARM", "Compiled", "EpochRecord", "StageOne",
           "StageTwo", "Unsupplied", "Values", "calls"]

#: a block's input or output values by name: an array of words (K/V rows, a call's operand or result) or, for what the
#: engine holds as a record (the requests, the cache's index), a JSON value
Values = dict[str, Any]
#: the directory of an epoch's recorded replays, which hold request values, and in a replay's, what it took
RECORDED, REPLAY = "recorded", "replay.json"
#: a stage-one block's replays, by what each keeps: every step's values hashed, the named steps' calls logged, and the
#: views the named Calls read
INTERIOR, LOGGED, KEPT = "interior", "logged", "kept"
#: in `EpochRecord.replays`, the unobserved run of a block before a second engine's first recorded replay of it
WARM = "warm"
#: the directory of an epoch's step templates (`replay.recorded.Recorded.template`), each by its SHA-256
TEMPLATES = "templates"
#: the cut's log of a serving engine core under `recorder.epoch_plugin.CUT`, named by its process (`cut_plugin.make`)
CORE_LOG = re.compile(r"cut\.(\d+)\.jsonl")


@dataclass(frozen=True)
class StageOne:
    """The stage-one block that boundary ``boundary`` opens: the engine steps up to the next boundary."""

    boundary: int


@dataclass(frozen=True)
class StageTwo:
    """The call block that is, on rank ``rank``, unit ``unit`` of the description's template ``template`` (the epoch's
    units of a template as its ``step`` records number them): one call of the template's Definition."""

    rank: int
    template: int
    unit: int


class Unsupplied(LookupError):
    """The blocks of ``why`` cannot be supplied, each with why."""

    def __init__(self, why: Mapping[Any, str]) -> None:
        self.why = dict(why)
        super().__init__("; ".join(f"{b}: {reason}" for b, reason in self.why.items()))


def _unstated(template: Mapping[str, Any], step: Mapping[str, Any]) -> str | None:
    if "gap" in template:
        return f"no Call: template {template['template']} is a call no Definition states ({template['gap']})"
    if "wires" not in step:
        return f"unwired: the description states no wires for step {step['step']} ({step.get('unwired')})"
    return None


def calls(d: Description, boundary: int) -> list[tuple[int, int, int, int, str | None]]:
    """The calls the description ``d`` holds in the stage-one block ``boundary`` opens, on each rank, as runs in step
    order: the step, the template, its first unit and how many, and why the description states none of them (a
    template of no Definition, a step it states no wires for; None: it states them)."""
    return [(int(r["step"]), t, at, n, _unstated(d.templates[t], r)) for r in d.steps if r["block"] == boundary
            for t, n, at in r["units"]]


def _described(d: Description, blocks: Sequence[StageTwo]) -> tuple[dict, dict[StageTwo, str], dict]:
    """Where the description ``d`` puts each of ``blocks``: its stage-one block, its step, the Definition at its rank,
    its place among the step's units of the template and how many those are; else why it cannot be supplied. With
    them, at each rank and step that holds one, the units the step's wires expand to."""
    asked: dict[int, list[StageTwo]] = {}
    for b in blocks:
        asked.setdefault(b.template, []).append(b)
    where: dict[StageTwo, tuple[int, int, str, int, int]] = {}
    why: dict[StageTwo, str] = {}
    steps: dict[int, Mapping[str, Any]] = {}
    for r in d.steps:
        for t, n, at in r["units"]:
            for b in asked.get(t, ()):
                if at <= b.unit < at + n and 0 <= b.rank < d.ranks:
                    if (no := _unstated(d.templates[t], r)) is not None:
                        why[b] = no
                        continue
                    where[b] = (int(r["block"]), int(r["step"]), d.definition(t, b.rank), b.unit - at, n)
                    steps[r["step"]] = r
    for b in blocks:
        if not 0 <= b.rank < d.ranks:
            why[b] = f"the description's ranks are 0 up to {d.ranks}"
        elif b not in where and b not in why:
            why[b] = f"the description holds no unit {b.unit} of template {b.template}"
    stated = {(rank, s): d.units(steps[s], rank) for rank, s in {(b.rank, s) for b, (_, s, _, _, _) in where.items()}}
    return where, why, stated


class Compiled(Log):
    """An epoch's circuit description: `more` first compiles the advice appended since, where the epoch has the
    compiler. ``compile_s`` is the seconds the compiler's step function has taken, the reading and the writing of the
    two logs left out; `read_bits`, the advice's length so far."""

    def __init__(self, path: Path, advice: Log | None, compiler: Compiler | None) -> None:
        super().__init__(path)
        self._advice, self._compiler = advice, compiler
        self.compile_s = 0.0
        if compiler is not None:
            path.write_bytes(b"")

    @property
    def read_bits(self) -> int | None:
        """The bits of advice compiled so far, as the compiler counts them against its limit (None: no compiler)."""
        return None if self._compiler is None else self._compiler.read_bits

    def compile(self) -> None:
        if self._compiler is None or self._advice is None:
            return
        records = self._advice.more()
        if records:
            with self.path.open("a") as f:
                for r in records:
                    t = time.perf_counter()
                    made = self._compiler.feed(r)
                    self.compile_s += time.perf_counter() - t
                    for out in made:
                        f.write(json.dumps(out, separators=(",", ":")) + "\n")

    def more(self) -> list[dict[str, Any]]:
        self.compile()
        return super().more()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        self.compile()
        return super().__iter__()



class EpochRecord:
    """One epoch's record in ``directory`` (the module's docstring). With ``compiler``, reading `description` compiles
    the advice appended since; without, it reads what another process compiled. ``phi`` is the engine the epoch was
    served with, and ``second(header)`` builds the second engine for replays, a `replay.window_rerun.Rerun` over an
    engine built as the served one (``header``: the advice's first record) that executes eagerly. With ``evaluate`` a
    replay keeps, beside a named Call's values, the weights its Definition reads, and the Call's Definition is evaluated
    on them (`replay.recorded.Recorded.evaluate`). ``workers`` is how many processes fold a replay's recordings, a step
    of a rank each (0: this one): of one that ends without a result, or under ``fold_s`` takes more seconds and is
    stopped, the step's values are unread. ``replays`` holds, for each stage-one block replayed, what each of its
    replays took. Waiting for serving to stop appending (`close`, `release`), it looks for the advice's close every
    `recorder.epoch_plugin.LOOK_S` seconds of ``sleep``, and past ``close_s`` seconds of them (None: no limit) refuses
    to wait more."""

    def __init__(self, directory: Path, compiler: Compiler | None = None, *, phi: Phi | None = None,
                 second: Callable[[dict[str, Any]], Any] | None = None, evaluate: bool = False, workers: int = 0,
                 fold_s: float | None = None, close_s: float | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.advice = Log(self.dir / plugin.ADVICE)
        self.values = Log(self.dir / plugin.VALUES)
        self.description = Compiled(self.dir / plugin.CIRCUIT, Log(self.dir / plugin.ADVICE) if compiler else None, compiler)
        self._phi, self._make_second, self._evaluate, self._workers, self._fold_s = phi, second, evaluate, workers, fold_s
        self._close_s, self._sleep = close_s, sleep
        self.replays: dict[int, dict[str, Any]] = {}
        self._evaluated: dict[StageTwo, dict[str, Any]] = {}
        self._second: Any = None
        self._warm: set[int] = set()
        self._interiors: dict[int, tuple[tuple[int, ...] | None, dict[int, tuple[dict[str, Any], Any]]]] = {}

    def close(self) -> None:
        """Close the epoch: ask serving to stop appending, wait until the advice ends with its close (its engine core
        takes the epoch's last boundary at its next step, so one that holds no request takes none until one comes),
        and compile the description through it, where this epoch compiles it. Refused where serving stopped without
        a close (its engine core's process ended, or no engine core recorded the epoch) or ``close_s`` passed."""
        if why := self._stop():
            raise RuntimeError(f"the epoch in {self.dir} cannot close: {why}")
        self.description.compile()

    def closed(self) -> bool:
        """Whether the advice ends with its close."""
        path = self.advice.path
        if not path.is_file():
            return False
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 256))
            tail = f.read()
        last = tail[:-1].rsplit(b"\n", 1)[-1] if tail.endswith(b"\n") else b""
        return last.startswith(b"{") and json.loads(last).get("kind") == "close"

    def _stop(self) -> str | None:
        """Ask serving to stop appending and wait until it has: None once the advice ends with its close, else why
        serving stopped without one. The engine core is a process on this host, named by its cut's log."""
        if self.closed():
            return None
        (self.dir / plugin.CLOSE).touch()
        waited = 0.0
        while not self.closed():
            cores = sorted(int(m[1]) for p in (self.dir / plugin.CUT).glob("cut.*.jsonl") if (m := CORE_LOG.fullmatch(p.name)))
            if not cores:
                return "no engine core recorded it (its cut's log names none): serving never started"
            if not any(map(alive, cores)):
                # the engine core may have written the close and ended since the look above
                return None if self.closed() else f"its engine core, process {cores[0]}, ended before the advice's close"
            if self._close_s is not None and waited >= self._close_s:
                raise TimeoutError(f"the advice in {self.dir} has no close after {waited:g} s, and its engine core, process "
                                   f"{cores[0]}, still runs: it takes the last boundary at a step, and steps only on a request")
            self._sleep(plugin.LOOK_S)
            waited += plugin.LOOK_S
        return None

    def release(self) -> None:
        """Delete what the record kept of the epoch's values: the K/V at each boundary, the request values and the
        replays' records. First serving stops appending (`close`'s wait, where an epoch whose serving ended without
        a close is released too) and replay stops (the second engine's hooks off it, and the epoch's hold on it
        dropped). The advice stays, rid of the request values an epoch recorded as one log holds in its records, and so
        do the description and the cut's log. Idempotent: a deletion that fails is named once the others are done, and
        the next call tries it again."""
        self._stop()
        second, self._second = self._second, None
        self._warm.clear()
        if second is not None:
            second.uninstall()
        failed: list[str] = []
        for path in (self.dir / plugin.BOUNDARIES, self.dir / RECORDED, self.values.path):
            if path.is_dir():
                shutil.rmtree(path, onexc=lambda _, p, e: failed.append(f"{p}: {e}"))
            else:
                try:
                    path.unlink(missing_ok=True)
                except OSError as e:
                    failed.append(f"{path}: {e}")
        try:
            self._advice_alone()
        except OSError as e:
            failed.append(f"{self.advice.path}: {e}")
        if failed:
            raise OSError(f"the epoch's values in {self.dir} are not all deleted, and the next release "
                          f"tries again: {'; '.join(failed)}")

    def _advice_alone(self) -> None:
        """Rewrite an advice recorded as one log as the advice alone (`recorder.step_trace.split`): the records the
        compiler reads are the same, and each reader of the advice reads on from the same record."""
        path = self.advice.path
        if not path.is_file():
            return
        old = path.read_bytes()
        lines = old[:old.rfind(b"\n") + 1].splitlines(keepends=True)
        head = json.loads(lines[0]) if lines else {}
        if head.get("kind") != "header" or "advice" in head:
            return
        new = [record_line(split(json.loads(line))[0]).encode() for line in lines]
        at = {0: 0}
        a = b = 0
        for x, y in zip(lines, new):
            a, b = a + len(x), b + len(y)
            at[a] = b
        tmp = path.with_name(path.name + ".alone")
        tmp.write_bytes(b"".join(new))
        os.replace(tmp, path)
        for log in (self.advice, self.description._advice):
            if log is not None:
                log._at = at[log._at]

    def _records(self) -> Iterator[dict[str, Any]]:
        """The advice's records, each with its request values (the module's docstring)."""
        from verity_vllm.recorder.step_trace import joined

        return joined(self.advice, self.values if self.values.path.is_file() else None)

    # ------------------------------------------------------------------------------------------------- stage one

    def _index(self, k: int) -> tuple[Path, dict[str, Any]]:
        d = self.dir / plugin.BOUNDARIES / f"edge-{k}"
        if not (d / "index.json").is_file():
            raise LookupError(f"the epoch holds no boundary {k}")
        return d, json.loads((d / "index.json").read_text())

    def _windows(self, boundaries: Iterable[int]) -> dict[int, dict[str, Any]]:
        """What the record says of the stage-one block each of ``boundaries`` opens, read in one pass over the advice:
        its two boundaries as kept (``opening``, ``closing``, with their directories), its steps (``lo`` up to ``hi``,
        each step's record in ``steps``), the requests open at its first boundary (``held``: each with its prompt, its
        sampling and the tokens it had emitted), those that arrived in it (``arrivals``: each with the step it arrived
        before, and whether the prefix cache was emptied before it), and the tokens each request emitted in it
        (``tokens``)."""
        out: dict[int, dict[str, Any]] = {}
        for k in sorted(set(boundaries)):
            (d0, opening), (d1, closing) = self._index(k), self._index(k + 1)
            out[k] = {"boundary": k, "dir": d0, "closing_dir": d1, "opening": opening, "closing": closing,
                      "lo": opening["at"]["before_step"], "hi": closing["at"]["before_step"],
                      "empty": opening["at"]["after_empty"], "held": [], "arrivals": [], "steps": {}, "tokens": {}}
        if not out:
            return out
        last = max(w["hi"] for w in out.values())
        opens: dict[str, dict[str, Any]] = {}
        reset = False
        for r in self._records():
            kind = r["kind"]
            if kind == "header":
                for w in out.values():
                    w["header"] = r
            elif kind == "arrive":
                rid, at = r["request"], r["before_step"]
                opens[rid] = {"id": rid, "prompt": r["prompt"], "sampling": r["sampling"], "tokens": []}
                for w in out.values():
                    far = {h["id"] for h in w["closing"]["held"]}
                    if w["lo"] <= at < w["hi"] or (at == w["hi"] and rid in far):
                        if any(h["id"] == rid for h in w["opening"]["held"]):
                            continue
                        w["arrivals"].append({**opens[rid], "tokens": [], "before_step": at,
                                              "after_empty": r.get("after_empty", 0), "reset_before": reset})
                reset = False
            elif kind == "reset":
                reset = True
            elif kind == "boundary":
                if reset:
                    raise RuntimeError(f"the prefix cache was emptied before boundary {r['boundary']} and no request "
                                       "arrived after it in the block: a replay empties it before an arrival")
                for w in out.values():
                    if w["boundary"] == r["boundary"]:
                        held = {h["id"]: h for h in w["opening"]["held"]}
                        w["held"] = [{**opens[rid], "tokens": list(opens[rid]["tokens"]), **held[rid]} for rid in held]
            elif kind == "step":
                for w in out.values():
                    if w["lo"] <= r["step"] < w["hi"]:
                        w["steps"][r["step"]] = r
                        for rid, ids in r["tokens"].items():
                            w["tokens"].setdefault(rid, []).extend(ids)
                for rid, ids in r["tokens"].items():
                    opens[rid]["tokens"].extend(ids)
                for rid in r["finished"]:
                    opens.pop(rid, None)
                if r["step"] >= last:
                    break
            elif kind == "finish":
                opens.pop(r["request"], None)
        for k, w in out.items():
            if len(w["held"]) != len(w["opening"]["held"]):
                raise LookupError(f"the advice holds no boundary {k}: its engine core has not written it yet")
            before = {h["id"]: h["n"] for h in w["held"]}
            if short := [h["id"] for h in w["held"] if len(h["tokens"]) != h["n"]]:
                raise RuntimeError(f"boundary {k} holds {short[0]} with another count of tokens than the advice's steps "
                                   "before it emitted")
            for h in w["closing"]["held"]:
                if len(w["tokens"].get(h["id"], ())) != h["n"] - before.get(h["id"], 0):
                    raise RuntimeError(f"boundary {k + 1} holds {h['id']} with another count of tokens than the "
                                       "advice's steps before it emitted")
        return out

    def _pages(self, d: Path, ranks: int) -> Values:
        import numpy as np

        out: Values = {}
        for rank in range(ranks):
            meta = d / f"rows-{rank}.json"
            if not meta.is_file():
                raise LookupError(f"{d.name}'s K/V pages of rank {rank} are still being written")
            m = json.loads(meta.read_text())
            n, at = len(m["blocks"]), 0
            rows = np.memmap(d / f"rows-{rank}.bin", dtype=np.uint8, mode="r") if n else np.zeros(0, np.uint8)
            out[f"kv/rank{rank}/blocks"] = np.asarray(m["blocks"], dtype=np.int64)
            for part, width in enumerate(m["parts"]):
                out[f"kv/rank{rank}/part{part}"] = rows[at:at + n * width].reshape(n, width)
                at += n * width
        return out

    def _stage_one(self, w: Mapping[str, Any]) -> tuple[Values, Values]:
        opening, closing = w["opening"], w["closing"]
        open_far = [{k: h[k] for k in ("id", "n", "status", "preemptions")} for h in closing["held"]]
        inputs: Values = {
            "kv/index": opening["pool"], "kv/from": opening["from"],
            "requests": [{**h, "generator": opening["generators"].get(h["id"])} for h in w["held"]],
            "preempted": opening["preempted"], "arrivals": w["arrivals"]}
        outputs: Values = {
            **self._pages(w["closing_dir"], len(closing["rows"]["ranks"])), "kv/index": closing["pool"],
            "kv/from": closing["from"], "tokens": w["tokens"],
            "requests": [{**h, "generator": closing["generators"].get(h["id"])} for h in open_far],
            "preempted": closing["preempted"]}
        return inputs, outputs

    # ------------------------------------------------------------------------------------------------- stage two

    def _replay(self, w: Mapping[str, Any], name: str, *, record: Sequence[int] = (), log: Sequence[int] = (),
                digest: Sequence[int] | bool = False, wanted: Mapping[int, Mapping] | None = None) -> Path:
        """Replay the stage-one block ``w`` (`_windows`) on the second engine, observed from its first step: the calls
        of steps ``log`` logged, the values of ``digest`` (True: of every step) hashed, and of steps ``record`` the
        views ``wanted`` names for each rank kept. Returns the directory its ranks' recordings are in, ``name`` under
        the block's. Refused where the replay's tokens or its closing boundary are not the served ones. A replay
        the epoch already holds, asked the same, is not run again."""
        from verity_vllm.replay.window_rerun import Arrival, Window

        def window(**recording: Any) -> Any:
            return Window(
                opening=w["dir"], lo=w["lo"], hi=w["hi"], empty=w["empty"],
                held={h["id"]: (h["prompt"], S.params(h), h["tokens"]) for h in w["held"]},
                arrivals=[Arrival(a["id"], a["prompt"], S.params(a), a["before_step"], a["after_empty"], a["reset_before"])
                          for a in w["arrivals"]],
                closing=w["closing_dir"], **recording)

        k = w["boundary"]
        into = self.dir / RECORDED / f"block-{k}" / name
        asked = {"record": sorted(record), "log": sorted(log), "digest": digest if isinstance(digest, bool) else sorted(digest),
                 "wanted": None if wanted is None else hashlib.sha256(json.dumps(wanted, sort_keys=True).encode()).hexdigest()}
        if (into / REPLAY).is_file():
            took = json.loads((into / REPLAY).read_text())
            if not took["differs"] and took["asked"] == asked:
                self.replays.setdefault(k, {})[name] = took
                return into
        if self._make_second is None:
            raise RuntimeError("a block's replayed values come from a replay, and this record has no second engine")
        if self._second is None:
            self._second = self._make_second(w["header"])
        if k not in self._warm:
            self._warm.add(k)
            got = self._second.window(window())
            differs = S.differs(w, got)
            self.replays.setdefault(k, {})[WARM] = ({x: got[x] for x in ("load_s", "wall_s", "compare_s")}
                                                    | {"differs": differs} | S.first(w, got))
            if differs:
                raise RuntimeError(f"the replay of the stage-one block boundary {k} opens is not the served one, in its "
                                   f"{', '.join(differs)}: its values are not the epoch's")
        shutil.rmtree(into, ignore_errors=True)
        got = self._second.window(window(record=list(record), into=into, log=list(log), digest=digest, wanted=wanted))
        differs = S.differs(w, got)
        took = {"steps": w["hi"] - w["lo"], "asked": asked, "load_s": got["load_s"], "wall_s": got["wall_s"],
                "compare_s": got["compare_s"], "differs": differs, **S.first(w, got),
                "ranks": got["recorded"] and [{x: v for x, v in r.items() if x != "steps"} for r in got["recorded"]["ranks"]]}
        self.replays.setdefault(k, {})[name] = took
        into.mkdir(parents=True, exist_ok=True)
        (into / REPLAY).write_text(json.dumps(took))
        if differs:
            raise RuntimeError(f"the replay of the stage-one block boundary {k} opens is not the served one, in its "
                               f"{', '.join(differs)}: its values are not the epoch's")
        return into

    def interior(self, boundary: int, steps: Iterable[int] | None = None) -> dict[int, tuple[dict[str, Any], Any]]:
        """The interior of the stage-one block ``boundary`` opens (the module's docstring), by rank: the index of its
        steps, the block's first step 0 (each one's ``step``, its ``at`` and ``n``, its values' place among the
        records, and its ``signature``, which steps that ran the same calls on the same shapes share), and the records
        (`replay.digests.DIGEST`: a value's call, its path there, its bytes and their SHA-512; a value too large or
        not readable on the host is listed without one). It holds no value. Under ``steps``, engine steps of the
        block, it is the interior of those steps alone, which the replay alone observes; without ``steps`` it is the
        interior the epoch last made of the block, or the whole. `supply` reads none of it."""
        if steps is not None:
            steps = tuple(sorted(set(steps)))
        if boundary not in self._interiors or steps not in (None, self._interiors[boundary][0]):
            self._interiors[boundary] = (steps, self._interior(self._windows([boundary])[boundary], steps))
        return self._interiors[boundary][1]

    def _interior(self, w: Mapping[str, Any], steps: tuple[int, ...] | None) -> dict[int, tuple[dict[str, Any], Any]]:
        from verity_vllm.replay.digests import read_digests

        if self._phi is None:
            raise RuntimeError("a block's interior comes from a replay, and this record was given no φ")
        if steps is not None and not all(w["lo"] <= s < w["hi"] for s in steps):
            raise LookupError(f"steps {steps[0]} to {steps[-1]} are not all of the stage-one block boundary "
                              f"{w['boundary']} opens, steps {w['lo']} up to {w['hi']}")
        into = self._replay(w, INTERIOR, digest=True if steps is None else list(steps))
        asked = list(range(w["hi"] - w["lo"])) if steps is None else [s - w["lo"] for s in steps]
        out = {}
        for rank in range(int(self._phi.tp["world"])):
            index, rows = read_digests(into / f"rank{rank}")
            if [x["step"] for x in index["steps"]] != asked:
                raise RuntimeError(f"rank {rank}'s observer hashed {len(index['steps'])} steps of the {len(asked)} asked "
                                   f"of the stage-one block boundary {w['boundary']} opens")
            out[rank] = (index, rows)
        return out

    def _jobs(self, job: Callable[[dict[str, Any]], dict[str, Any]], jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        workers = min(self._workers, len(jobs))
        if workers > 1 or workers and self._fold_s is not None:
            return bounded(job, jobs, workers, self._fold_s)
        return [job(j) for j in jobs]

    def _fold_differs(self, stated: list[list], template: Mapping[str, Any] | None) -> str | None:
        """Where the fold's template of a step (`name_calls`' ``template``) parts from the units the description's wires
        expand to at its rank (``stated``); None where they are the same."""
        path = self.dir / TEMPLATES / f"{(template or {}).get('sha256')}.json.gz"
        if not path.is_file():
            return "the fold filed no template of the step"
        with gzip.open(path, "rb") as f:
            folded = json.load(f)["units"]
        if digest(stated) == digest(folded):
            return None
        return first_difference(stated, folded) or "the same calls, merged otherwise"

    def _stage_two(self, blocks: list[StageTwo], why: dict[Any, str]) -> dict[Any, tuple[Values, Values]]:
        from verity_vllm.replay import recorded as R
        from verity_vllm.replay.digests import read_digests

        where, unstated, stated = _described(read_description(self.description), blocks)
        why |= unstated
        by_block: dict[int, list[StageTwo]] = {}
        for b, (k, *_) in where.items():
            by_block.setdefault(k, []).append(b)
        out: dict[Any, tuple[Values, Values]] = {}
        for k, mine in sorted(by_block.items()):
            if self._phi is None:
                why |= dict.fromkeys(mine, "a call's values come from a replay, and this record was given no φ")
                continue
            steps = sorted({where[b][1] for b in mine})
            try:
                w = self._windows([k])[k]
                logged = self._replay(w, LOGGED, log=steps, digest=steps)
            except (RuntimeError, LookupError) as e:
                why |= dict.fromkeys(mine, f"{type(e).__name__}: {e}")
                continue
            lo, kv = w["lo"], w["header"]["config"].get("kv_cache_dtype", "auto")
            drafts = w["header"]["config"].get("speculative")
            phi = self._phi
            at: dict[tuple[int, int], list[StageTwo]] = {}
            for b in mine:
                at.setdefault((b.rank, where[b][1]), []).append(b)
            pairs = sorted(at)
            jobs = {(rank, step): {
                "directory": str(logged / f"rank{rank}"), "step": step - lo, "units": [where[b][2:] for b in at[rank, step]],
                "weights": self._evaluate, "evaluate": self._evaluate, "templates": str(self.dir / TEMPLATES),
                "fold": {"role": str(phi.model.get("role") or phi.model.get("repo")), "hf_config": phi.hf_config,
                         "world": int(phi.tp["world"]), "rank": rank, "kv_cache_dtype": kv,
                         "speculative": int(drafts["num_speculative_tokens"]) if drafts else 0,
                         "repo": phi.model.get("repo"), "revision": phi.model.get("revision"),
                         "target": phi.target_profile().to_json(), "requests": S.before(w, step)}}
                for rank, step in pairs}
            t = time.monotonic()
            named = dict(zip(pairs, self._jobs(R.name_calls, [jobs[p] for p in pairs])))
            took = self.replays[k]
            took["name_s"], took["name_fold_s"] = time.monotonic() - t, [x["fold_s"] for x in named.values()]
            took["templates"] = {f"{rank}/{step}": got.get("template") for (rank, step), got in named.items()}
            live: dict[tuple[int, int], list[StageTwo]] = {}
            for (rank, step), got in named.items():
                if "unread" in got:
                    why |= dict.fromkeys(at[rank, step], f"the fold of rank {rank}'s step {step} read no Call: {got['unread']}")
                elif differs := self._fold_differs(stated[rank, step], got.get("template")):
                    why |= dict.fromkeys(at[rank, step], f"the replay's fold of rank {rank}'s step {step} is not the "
                                                         f"description's: {differs}")
                else:
                    for b, one in zip(at[rank, step], got["units"], strict=True):
                        if "why" in one:
                            why[b] = f"the replay holds no such Call: {one['why']}"
                        else:
                            live.setdefault((rank, step), []).append(b)
            if not live:
                continue
            # the views the next replay keeps, by rank, call and path: a rank's own, and those a Call of another rank
            # reads of it (its part of a collective)
            wanted: dict[int, dict[int, Any]] = {}
            for (rank, _), got in ((p, named[p]) for p in live):
                for of, views_of in ((rank, got.get("wanted", {})), *got.get("peers", {}).items()):
                    for call, paths in views_of.items():
                        for path, views in paths.items():
                            held = wanted.setdefault(of, {}).setdefault(call, {}).setdefault(path, [])
                            held += [v for v in views if v not in held]
            ranks = sorted({rank for rank, _ in live})
            try:
                first = {rank: read_digests(logged / f"rank{rank}") for rank in ranks}
                kept = self._replay(w, KEPT, record=steps, log=steps, digest=steps, wanted=wanted)
                again = {rank: read_digests(kept / f"rank{rank}") for rank in ranks}
                for rank, step in live:
                    a, b = S.step_of(first[rank][0], step - lo), S.step_of(again[rank][0], step - lo)
                    if (a["first"], a["next"]) != (b["first"], b["next"]):
                        raise RuntimeError(f"rank {rank}'s calls of step {step} are {a['first']} up to {a['next']} in the "
                                           f"replay that logged them and {b['first']} up to {b['next']} in the one that "
                                           "kept their views: the views kept are not those of the Calls named")
            except (RuntimeError, LookupError) as e:
                why |= dict.fromkeys((b for bs in live.values() for b in bs), f"{type(e).__name__}: {e}")
                continue
            t = time.monotonic()
            read = dict(zip(live, self._jobs(R.read_calls, [
                {**jobs[p], "directory": str(kept / f"rank{p[0]}"), "units": [where[b][2:] for b in live[p]]} for p in live])))
            took["read_s"], took["read_fold_s"] = time.monotonic() - t, [x["fold_s"] for x in read.values()]
            for (rank, step), got in read.items():
                if "unread" in got:
                    why |= dict.fromkeys(live[rank, step], f"the fold of rank {rank}'s step {step} read no Call: {got['unread']}")
                    continue
                for b, one in zip(live[rank, step], got["units"], strict=True):
                    if "inputs" not in one:
                        why[b] = f"the replay holds no values of the Call: {one.get('why')}"
                        continue
                    out[b] = (one["inputs"], one["outputs"])
                    if "twin" in one:
                        self._evaluated[b] = one["twin"]
        return out

    def supply(self, blocks: Iterable[StageOne | StageTwo]) -> dict[StageOne | StageTwo, tuple[Values, Values]]:
        """Every one of ``blocks`` with its input and its output values (the module's docstring): a stage-one block's
        from storage; a call block's, its Call's operands then its results in its Definition's port order (a
        registered value, which is no value of the block, left out), from replays of the stage-one block that holds it.
        Raises `Unsupplied`, naming each block it cannot supply and why, rather than leave one out."""
        blocks = list(dict.fromkeys(blocks))
        why: dict[Any, str] = {}
        one = [b.boundary for b in blocks if isinstance(b, StageOne)]
        try:
            windows = self._windows(one)
        except (RuntimeError, LookupError):
            windows = {}
            for k in one:
                try:
                    windows |= self._windows([k])
                except (RuntimeError, LookupError) as e:
                    why[StageOne(k)] = f"{type(e).__name__}: {e}"
        out: dict[Any, tuple[Values, Values]] = {}
        for k, w in windows.items():
            try:
                out[StageOne(k)] = self._stage_one(w)
            except LookupError as e:
                why[StageOne(k)] = f"{type(e).__name__}: {e}"
        two = [b for b in blocks if isinstance(b, StageTwo)]
        if two:
            out |= self._stage_two(two, why)
        if why:
            raise Unsupplied(why)
        return out

    def evaluated(self) -> dict[StageTwo, dict[str, Any]]:
        """A diagnostic, under ``evaluate``: of each call block `supply` supplied, its
        Definition evaluated on its operands and held to its results (`replay.recorded.Recorded.evaluate`:
        ``compared``, ``agree``, ``first_diff``, ``why``)."""
        return dict(self._evaluated)
