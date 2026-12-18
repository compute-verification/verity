"""The vLLM adapter's interface to Verity's prover: what it registers, and each epoch's advice, circuit description and
values. Only the prover's code calls it; the adapter commits, samples, proves and decides nothing.

    adapter = Adapter(directory, phi, checkpoint, second=..., advice_bits=..., close_s=...)
    adapter.registration_inputs          # the compiler, by digest, its advice's format and length limit; the
                                         # registered values and the ranks holding each
    epoch = adapter.begin_epoch()
    epoch.advice.more()                  # the advice appended since the last call: everything the compiler reads
    epoch.circuit.more()                 # the circuit description appended since: compiler(advice)
    epoch.end_epoch()                    # returns once the advice ends with its close and the description is
                                         # compiled through it
    epoch.materialize_io(blocks)         # {block: (inputs, outputs)}
    epoch.release_values()               # stops recording and replay, and deletes what the adapter kept of the
                                         # epoch's values; the advice and the description stay

An epoch is a stored record, a directory another process reads too: the serving engine core writes its advice, the
request values beside it and the K/V cache at each boundary there (`pipeline.epoch_plugin`, under vLLM's own server),
and `Epoch.circuit` compiles the advice into the description beside it (`program.predict.epoch_circuit`), in the
caller's process and never on the engine's thread. One engine core records one epoch.

Of the two logs, `pipeline.epoch_plugin.ADVICE` is the advice, charged at its length: the scheduler's choices, and
of each request only what the compiler reads (its prompt's length, the kinds of its sampling, when it finished).
`pipeline.epoch_plugin.VALUES` is values, which enter a block through its ports and are never advice: each request's
prompt ids, sampling parameters and end token, by request, and the ids each step emitted and the stop each request
finished at, by step (`engine.step_trace.split`). The adapter joins the two (`engine.step_trace.joined`); an epoch
recorded as one log, without `VALUES`, holds the values in the advice's records.

A stage-one block (`StageOne`) is the engine steps between two boundaries. Its values come from storage: in, the K/V
cache at its first boundary (the cache's index, and for each cached block the boundary whose pages hold its rows: the
output of an earlier block), the requests open there (each with its prompt, its sampling, the tokens it has emitted
and its sampler's state) and the requests that arrive in it; out, the K/V pages it wrote, the cache's index at its
last boundary, the tokens it emitted and the requests open there.

A stage-one block's interior (`Epoch.interior`) is what its steps computed on each rank: of each step, every value
its calls produced, in the order they produced them, each by its SHA-512. It comes from a replay of the block on a
second engine (`pipeline.window_rerun`), started once: the engine loads the K/V cache at the block's first boundary and
runs its steps as the advice has them, its observer hashing each value on the way and keeping none
(`observe.capture`'s digests); an interior of some of the block's steps observes those alone. A replay whose tokens or whose K/V at the last boundary are not the served ones is
refused. Before the first replay of a block that a second engine records, it runs the block once unobserved: what an
engine builds at first use is then built, and each replay starts where a run of the block left the engine.

A stage-two block (`StageTwo`) is one kernel call: on one rank, the Call that produced one value of one step of the
interior. Its values, the Call's operands and results, come from two more replays of its stage-one block: one logs
the calls of the steps that hold a named value, which `check.match.recorded` folds to Calls of Definitions
(`name_calls`), and one keeps the views those Calls read (`read_calls`). A value's call is named across replays by
its place among its step's calls, which a replay's own count of the calls before the step does not move; both
replays hash the steps they log, and one that numbers a step's calls otherwise than the other is refused. `Epoch.found` says of each what the fold made
of the engine's call that produced the value (a Call of a Definition, a gap, a wire, a call it failed on), of a wire
where its value comes from and whether the interior hashed it as its source (`check.match.recorded.Recorded.source`:
a wire computes nothing, so its value is its source's), whether the value the last replay hashed is the interior's,
why the interior holds no digest of it where it holds none (``unhashed``, `observe.digests.UNHASHED`: two replays
can't be held to agree on it), and, where the adapter evaluates, whether the Call's Definition gives its results on
its operands. A block gets values only where it is a Call whose value is the interior's.

A step the description wires states its units by a wiring over segments (`program.predict.wiring`): `expand` gives its
units at a rank, in the form a logged step's template holds them (``TEMPLATES``), `digest` is what the two are held to
by, and `first_difference` says where they part.
"""
from __future__ import annotations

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

from verity_vllm.engine.step_trace import record_line, split
from verity_vllm.pipeline import epoch_plugin as plugin
from verity_vllm.program.predict.epoch_circuit import Compiler
from verity_vllm.program.predict.phi import Phi
from verity_vllm.program.predict.wiring import digest, expand, first_difference
from verity_vllm.records.schema_ids import EPOCH_ADVICE_SCHEMA as ADVICE_SCHEMA

__all__ = ["TEMPLATES", "Adapter", "Block", "Epoch", "Log", "RegistrationInputs", "StageOne", "StageTwo", "Values", "digest",
           "expand", "first_difference"]

#: a block's input or output values by name: an array of words (K/V rows, a call's operand or result) or, for what the
#: engine holds as a record (the requests, the cache's index), a JSON value
Values = dict[str, Any]
#: the directory of an epoch's recorded replays, which hold request values, and in a replay's, what it took
RECORDED, REPLAY = "recorded", "replay.json"
#: a stage-one block's replays, by what each keeps: every step's values hashed, the named steps' calls logged, and the
#: views the named Calls read
INTERIOR, LOGGED, KEPT = "interior", "logged", "kept"
#: the fields of a step's record a replay is read against, beside its tokens (`engine.step_trace`): the requests it
#: ran, each from which position and for how many tokens, those new, resumed, served from the cache and preempted in
#: it, what each emitted, and those it finished
STEP_FIELDS = ("rows", "new", "resumed", "cache_hit", "preempted", "emitted", "finished")
#: in `Epoch.replays`, the unobserved run of a block before a second engine's first recorded replay of it
WARM = "warm"
#: the directory of an epoch's step templates (`check.match.recorded.Recorded.template`), each by its SHA-256
TEMPLATES = "templates"
#: the cut's log of a serving engine core under `pipeline.epoch_plugin.CUT`, named by its process (`cut_plugin.make`)
CORE_LOG = re.compile(r"cut\.(\d+)\.jsonl")
#: the sampling fields of an arrival that a replay does not give its engine, each with the values at which vLLM's
#: sampler does nothing for it: a request served at another is refused
UNAPPLIED = {"min_p": (0, 0.0), "presence_penalty": (0, 0.0), "frequency_penalty": (0, 0.0), "repetition_penalty": (1, 1.0),
             "min_tokens": (0,), "logit_bias": ({},), "n": (1,), "stop": ([], ""), "stop_token_ids": ([],)}


@dataclass(frozen=True)
class StageOne:
    """The stage-one block that boundary ``boundary`` opens: the engine steps up to the next boundary."""

    boundary: int


@dataclass(frozen=True)
class StageTwo:
    """An interior stage-two block: on rank ``rank``, the Call that produced value ``unit`` of engine step ``step``,
    the step's values in the order its stage-one block's interior lists them (`Epoch.interior`); where the engine's
    call folds to several Calls, the one ``unit`` picks among them."""

    rank: int
    step: int
    unit: int


Block = StageOne | StageTwo


@dataclass(frozen=True)
class RegistrationInputs:
    """What is registered before an epoch: the compiler by ``compiler``, the SHA-512 of the engine it compiles for
    (`Phi`) and of its code's files, with the name of the advice's format it reads (``advice``, the schema the advice
    log's header states) and the public advice length limit (``advice_bits``, the most bits of advice it compiles; None:
    none), and the registered values, each file of the checkpoint's weights with the ranks whose cards hold a share of
    it."""

    compiler: str
    values: Mapping[str, tuple[Path, tuple[int, ...]]]
    advice: str = ADVICE_SCHEMA
    advice_bits: int | None = None


class Log:
    """An append-only log of JSON records, a line each, read while another process appends to it."""

    def __init__(self, path: Path) -> None:
        self.path, self._at = Path(path), 0

    def more(self) -> list[dict[str, Any]]:
        """The whole records appended since the last call."""
        if not self.path.is_file():
            return []
        with self.path.open("rb") as f:
            f.seek(self._at)
            data = f.read()
        whole = data[:data.rfind(b"\n") + 1]
        self._at += len(whole)
        return [json.loads(line) for line in whole.splitlines()]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Every whole record, from the first."""
        if self.path.is_file():
            with self.path.open("rb") as f:
                for line in f:
                    if line.endswith(b"\n"):
                        yield json.loads(line)


class _Compiled(Log):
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


def _compiler_files() -> list[Path]:
    package = Path(__file__).resolve().parent
    return sorted([*(package / "program" / "predict").glob("*.py"), package / "engine" / "step_trace.py"])


class Adapter:
    """vLLM, attached to Verity's prover: ``directory`` is the one its serving engine core records its epoch in
    (``VERITY_EPOCH``'s ``dir``), ``phi`` the engine it serves with, ``checkpoint`` the directory of its weights, and
    ``second(header)`` builds the second engine for replays, a `pipeline.window_rerun.Rerun` over an engine built as
    the served one (``header``: the advice's first record, the served engine's configuration) that executes eagerly.
    With ``evaluate`` a replay keeps, beside a named Call's values, the weights its Definition reads, and the Call's
    Definition is evaluated on them (`check.match.recorded.Recorded.evaluate`). ``workers`` is how many processes
    fold a replay's recordings, a step of a rank each (0: this one), each fold a process of its own: of one that ends
    without a result (killed for its memory, say), or under ``fold_s`` takes more seconds and is stopped, the step's
    values are unread. ``advice_bits`` is the public advice length limit the compiler is registered with and refuses
    an advice past (None: none). ``close_s`` and ``sleep`` are the epoch's (`Epoch`)."""

    def __init__(self, directory: Path, phi: Phi, checkpoint: Path, *,
                 second: Callable[[dict[str, Any]], Any] | None = None, evaluate: bool = False, workers: int = 0,
                 fold_s: float | None = None, advice_bits: int | None = None, close_s: float | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.dir, self.phi, self.checkpoint, self.second = Path(directory), phi, Path(checkpoint), second
        self.evaluate, self.workers, self.fold_s, self.advice_bits = evaluate, workers, fold_s, advice_bits
        self.close_s, self.sleep = close_s, sleep
        self._epoch: Epoch | None = None

    @property
    def registration_inputs(self) -> RegistrationInputs:
        h = hashlib.sha512(json.dumps(self.phi.to_json(), sort_keys=True, separators=(",", ":")).encode())
        package = Path(__file__).resolve().parent
        for p in _compiler_files():
            h.update(str(p.relative_to(package)).encode() + b"\0" + p.read_bytes())
        ranks = tuple(range(int(self.phi.tp["world"])))
        return RegistrationInputs(h.hexdigest(), {p.name: (p, ranks) for p in sorted(self.checkpoint.glob("*.safetensors"))},
                            ADVICE_SCHEMA, self.advice_bits)

    def begin_epoch(self) -> Epoch:
        """The epoch the serving engine core records. An engine core records one."""
        if self._epoch is not None:
            raise RuntimeError("the serving engine core records one epoch, and it is open: a second epoch needs an "
                               "engine core of its own")
        self._epoch = Epoch(self.dir, Compiler(self.phi, advice_bits=self.advice_bits), self, close_s=self.close_s,
                            sleep=self.sleep)
        return self._epoch


class Epoch:
    """One epoch's record in ``directory`` (the module's docstring). With ``compiler``, reading `circuit` compiles the
    advice appended since; without, it reads what another process compiled. ``adapter`` gives a replay its second
    engine and the model it folds a recording under. ``replays`` holds, for each stage-one block replayed, what each
    of its replays took, and ``found``, for each stage-two block asked for, what its replays found of it (the
    module's docstring). Waiting for serving to stop appending (`end_epoch`, `release_values`), it looks for the
    advice's close every `pipeline.epoch_plugin.LOOK_S` seconds of ``sleep``, and past ``close_s`` seconds of them
    (None: no limit) refuses to wait more."""

    def __init__(self, directory: Path, compiler: Compiler | None = None, adapter: Adapter | None = None, *,
                 close_s: float | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.dir, self.adapter = Path(directory), adapter
        self.dir.mkdir(parents=True, exist_ok=True)
        self.advice = Log(self.dir / plugin.ADVICE)
        self.values = Log(self.dir / plugin.VALUES)
        self._close_s, self._sleep = close_s, sleep
        self.circuit = _Compiled(self.dir / plugin.CIRCUIT, Log(self.dir / plugin.ADVICE) if compiler else None, compiler)
        self.replays: dict[int, dict[str, Any]] = {}
        self.found: dict[StageTwo, dict[str, Any]] = {}
        self._second: Any = None
        self._warm: set[int] = set()
        self._interiors: dict[int, tuple[tuple[int, ...] | None, dict[int, tuple[dict[str, Any], Any]]]] = {}

    def end_epoch(self) -> None:
        """Close the epoch: ask serving to stop appending, wait until the advice ends with its close (its engine core
        takes the epoch's last boundary at its next step, so one that holds no request takes none until one comes),
        and compile the description through it, where this epoch compiles it. Refused where serving stopped without
        a close (its engine core's process ended, or no engine core recorded the epoch) or ``close_s`` passed."""
        if why := self._stop():
            raise RuntimeError(f"the epoch in {self.dir} cannot close: {why}")
        self.circuit.compile()

    def _closed(self) -> bool:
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
        if self._closed():
            return None
        (self.dir / plugin.CLOSE).touch()
        waited = 0.0
        while not self._closed():
            cores = sorted(int(m[1]) for p in (self.dir / plugin.CUT).glob("cut.*.jsonl") if (m := CORE_LOG.fullmatch(p.name)))
            if not cores:
                return "no engine core recorded it (its cut's log names none): serving never started"
            if not any(map(_alive, cores)):
                # the engine core may have written the close and ended since the look above
                return None if self._closed() else f"its engine core, process {cores[0]}, ended before the advice's close"
            if self._close_s is not None and waited >= self._close_s:
                raise TimeoutError(f"the advice in {self.dir} has no close after {waited:g} s, and its engine core, process "
                                   f"{cores[0]}, still runs: it takes the last boundary at a step, and steps only on a request")
            self._sleep(plugin.LOOK_S)
            waited += plugin.LOOK_S
        return None

    def release_values(self) -> None:
        """Delete what the adapter kept of the epoch's values: the K/V at each boundary, the request values and the
        replays' records. First serving stops appending (`end_epoch`'s wait, where an epoch whose serving ended without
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
            raise OSError(f"the epoch's values in {self.dir} are not all deleted, and the next release_values "
                          f"tries again: {'; '.join(failed)}")

    def _advice_alone(self) -> None:
        """Rewrite an advice recorded as one log as the advice alone (`engine.step_trace.split`): the records the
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
        for log in (self.advice, self.circuit._advice):
            if log is not None:
                log._at = at[log._at]

    def records(self) -> Iterator[dict[str, Any]]:
        """The advice's records, each with its request values (the module's docstring)."""
        from verity_vllm.engine.step_trace import joined

        return joined(self.advice, self.values if self.values.path.is_file() else None)

    # ------------------------------------------------------------------------------------------------- stage one

    def _index(self, k: int) -> tuple[Path, dict[str, Any]]:
        d = self.dir / plugin.BOUNDARIES / f"edge-{k}"
        if not (d / "index.json").is_file():
            raise LookupError(f"the epoch holds no boundary {k}")
        return d, json.loads((d / "index.json").read_text())

    def windows(self, boundaries: Iterable[int]) -> dict[int, dict[str, Any]]:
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
        for r in self.records():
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
        """Replay the stage-one block ``w`` (`windows`) on the second engine, observed from its first step: the calls
        of steps ``log`` logged, the values of ``digest`` (True: of every step) hashed, and of steps ``record`` the
        views ``wanted`` names for each rank kept. Returns the directory its ranks' recordings are in, ``name`` under
        the block's. Refused where the replay's tokens or its closing boundary are not the served ones. A replay
        the epoch already holds, asked the same, is not run again."""
        from verity_vllm.pipeline.window_rerun import Arrival, Window

        def window(**recording: Any) -> Any:
            return Window(
                opening=w["dir"], lo=w["lo"], hi=w["hi"], empty=w["empty"],
                held={h["id"]: (h["prompt"], _params(h), h["tokens"]) for h in w["held"]},
                arrivals=[Arrival(a["id"], a["prompt"], _params(a), a["before_step"], a["after_empty"], a["reset_before"])
                          for a in w["arrivals"]],
                closing=w["closing_dir"], **recording)

        adapter = self.adapter
        k = w["boundary"]
        into = self.dir / RECORDED / f"block-{k}" / name
        asked = {"record": sorted(record), "log": sorted(log), "digest": digest if isinstance(digest, bool) else sorted(digest),
                 "wanted": None if wanted is None else hashlib.sha256(json.dumps(wanted, sort_keys=True).encode()).hexdigest()}
        if (into / REPLAY).is_file():
            took = json.loads((into / REPLAY).read_text())
            if not took["differs"] and took["asked"] == asked:
                self.replays.setdefault(k, {})[name] = took
                return into
        if adapter is None or adapter.second is None:
            raise RuntimeError("a stage-two block's values come from a replay, and this epoch was given no second engine")
        if self._second is None:
            self._second = adapter.second(w["header"])
        if k not in self._warm:
            self._warm.add(k)
            got = self._second.window(window())
            differs = _differs(w, got)
            self.replays.setdefault(k, {})[WARM] = ({x: got[x] for x in ("load_s", "wall_s", "compare_s")}
                                                    | {"differs": differs} | _first(w, got))
            if differs:
                raise RuntimeError(f"the replay of the stage-one block boundary {k} opens is not the served one, in its "
                                   f"{', '.join(differs)}: its values are not the epoch's")
        shutil.rmtree(into, ignore_errors=True)
        got = self._second.window(window(record=list(record), into=into, log=list(log), digest=digest, wanted=wanted))
        differs = _differs(w, got)
        took = {"steps": w["hi"] - w["lo"], "asked": asked, "load_s": got["load_s"], "wall_s": got["wall_s"],
                "compare_s": got["compare_s"], "differs": differs, **_first(w, got),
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
        (`observe.digests.DIGEST`: a value's call, its path there, its bytes and their SHA-512; a value too large or
        not readable on the host is listed without one). It holds no value. Under ``steps``, engine steps of the
        block, it is the interior of those steps alone, which the replay alone observes; the block's stage-two blocks
        are then in them, and without ``steps`` it is the interior the epoch last made of the block, or the whole."""
        if steps is not None:
            steps = tuple(sorted(set(steps)))
        if boundary not in self._interiors or steps not in (None, self._interiors[boundary][0]):
            self._interiors[boundary] = (steps, self._interior(self.windows([boundary])[boundary], steps))
        return self._interiors[boundary][1]

    def _interior(self, w: Mapping[str, Any], steps: tuple[int, ...] | None) -> dict[int, tuple[dict[str, Any], Any]]:
        from verity_vllm.observe.digests import read_digests

        if self.adapter is None:
            raise RuntimeError("a block's interior comes from a replay, and this epoch was given no adapter")
        if steps is not None and not all(w["lo"] <= s < w["hi"] for s in steps):
            raise LookupError(f"steps {steps[0]} to {steps[-1]} are not all of the stage-one block boundary "
                              f"{w['boundary']} opens, steps {w['lo']} up to {w['hi']}")
        into = self._replay(w, INTERIOR, digest=True if steps is None else list(steps))
        asked = list(range(w["hi"] - w["lo"])) if steps is None else [s - w["lo"] for s in steps]
        out = {}
        for rank in range(int(self.adapter.phi.tp["world"])):
            index, rows = read_digests(into / f"rank{rank}")
            if [x["step"] for x in index["steps"]] != asked:
                raise RuntimeError(f"rank {rank}'s observer hashed {len(index['steps'])} steps of the {len(asked)} asked "
                                   f"of the stage-one block boundary {w['boundary']} opens")
            out[rank] = (index, rows)
        return out

    def _block_of(self, steps: Iterable[int]) -> dict[int, int]:
        """The stage-one block each of ``steps`` is in, by the boundaries the epoch holds."""
        edges = sorted((json.loads((d / "index.json").read_text())["at"]["before_step"], int(d.name.split("-")[1]))
                       for d in (self.dir / plugin.BOUNDARIES).glob("edge-*") if (d / "index.json").is_file())
        out = {}
        for step in set(steps):
            inside = [k for (lo, k), (hi, _) in zip(edges, edges[1:]) if lo <= step < hi]
            if not inside:
                raise LookupError(f"the epoch holds no stage-one block with step {step}")
            out[step] = inside[0]
        return out

    def _jobs(self, job: Callable[[dict[str, Any]], dict[str, Any]], jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        workers = min(self.adapter.workers if self.adapter else 0, len(jobs))
        if workers > 1 or workers and self.adapter.fold_s is not None:
            return _bounded(job, jobs, workers, self.adapter.fold_s)
        return [job(j) for j in jobs]

    def _stage_two(self, blocks: list[StageTwo]) -> dict[Block, tuple[Values, Values]]:
        from verity_vllm.check.match import recorded as R
        from verity_vllm.check.match.interior import (
            held_value,
            records_of,
            step_of,
            unstable,
            value_of,
        )
        from verity_vllm.observe.digests import UNHASHED, read_digests

        adapter = self.adapter
        if adapter is None:
            raise RuntimeError("a stage-two block's values come from a replay, and this epoch was given no adapter")
        where = self._block_of(b.step for b in blocks)
        by_block: dict[int, list[StageTwo]] = {}
        for b in dict.fromkeys(blocks):
            by_block.setdefault(where[b.step], []).append(b)
        phi, out = adapter.phi, {}
        windows = self.windows(by_block)
        for k, mine in sorted(by_block.items()):
            w = windows[k]
            lo, kv = w["lo"], w["header"]["config"].get("kv_cache_dtype", "auto")
            drafts = w["header"]["config"].get("speculative")
            drafted = int(drafts["num_speculative_tokens"]) if drafts else 0
            interior = self.interior(k)
            value = {}
            for b in mine:
                index, rows = interior[b.rank]
                at = next((x for x in index["steps"] if x["step"] == b.step - lo), None)
                if at is None:
                    raise LookupError(f"the interior of the stage-one block boundary {k} opens does not hold step {b.step}")
                if not 0 <= b.unit < at["n"]:
                    raise LookupError(f"rank {b.rank}'s step {b.step} produced {at['n']} values, and value {b.unit} is asked for")
                value[b] = value_of(index, at, rows[at["at"] + b.unit])
            steps = sorted({b.step for b in mine})
            pairs = sorted({(b.rank, b.step) for b in mine})
            ranks = sorted({rank for rank, _ in pairs})
            logged = self._replay(w, LOGGED, log=steps, digest=steps)
            first = {rank: read_digests(logged / f"rank{rank}") for rank in ranks}
            # a call's id in the replays that log it: its step's first there, and its place in the step
            event = {b: step_of(first[b.rank][0], b.step - lo)["first"] + value[b][0] for b in mine}
            jobs = [{"directory": str(logged / f"rank{rank}"), "step": step - lo,
                     "units": [(event[b], b.unit) for b in mine if (b.rank, b.step) == (rank, step)],
                     "values": [(event[b], value[b][1]) for b in mine if (b.rank, b.step) == (rank, step)],
                     "records": records_of(*first[rank], step - lo),
                     "weights": adapter.evaluate, "evaluate": adapter.evaluate, "templates": str(self.dir / TEMPLATES),
                     "fold": {"role": str(phi.model.get("role") or phi.model.get("repo")), "hf_config": phi.hf_config,
                              "world": int(phi.tp["world"]), "rank": rank, "kv_cache_dtype": kv, "speculative": drafted,
                              "repo": phi.model.get("repo"), "revision": phi.model.get("revision"),
                              "target": phi.target_profile().to_json(), "requests": _before(w, step)}}
                    for rank, step in pairs]
            t = time.monotonic()
            named = dict(zip(pairs, self._jobs(R.name_calls, jobs)))
            took = self.replays[k]
            took["name_s"], took["name_fold_s"] = time.monotonic() - t, [x["fold_s"] for x in named.values()]
            # the views the next replay keeps, by rank, call and path: a rank's own, and those a Call of another rank
            # reads of it (its part of a collective)
            wanted: dict[int, dict[int, Any]] = {}
            for (rank, _), got in named.items():
                for of, calls in ((rank, got.get("wanted", {})), *got.get("peers", {}).items()):
                    for call, paths in calls.items():
                        for path, views in paths.items():
                            held = wanted.setdefault(of, {}).setdefault(call, {}).setdefault(path, [])
                            held += [v for v in views if v not in held]
            kept = self._replay(w, KEPT, record=steps, log=steps, digest=steps, wanted=wanted)
            t = time.monotonic()
            read = dict(zip(pairs, self._jobs(R.read_calls, [{**j, "directory": str(kept / f"rank{j['fold']['rank']}")}
                                                              for j in jobs])))
            took["read_s"], took["read_fold_s"] = time.monotonic() - t, [x["fold_s"] for x in read.values()]
            again = {rank: read_digests(kept / f"rank{rank}") for rank in ranks}
            for rank, step in pairs:
                a, b = step_of(first[rank][0], step - lo), step_of(again[rank][0], step - lo)
                if (a["first"], a["next"]) != (b["first"], b["next"]):
                    raise RuntimeError(f"rank {rank}'s calls of step {step} are {a['first']} up to {a['next']} in the replay "
                                       f"that logged them and {b['first']} up to {b['next']} in the one that kept their "
                                       f"views: the views kept are not those of the Calls named")
            took["templates"] = {f"{rank}/{step}": got.get("template") for (rank, step), got in named.items()}
            took["unstable"] = {name: {f"{rank}/{step}": n for rank, step in pairs
                                       if (n := unstable(interior[rank], other[rank], step - lo))}
                                for name, other in ((LOGGED, first), (KEPT, again))}
            for b in mine:
                name, second = named[b.rank, b.step], read[b.rank, b.step]
                index, rows = again[b.rank]
                at = step_of(index, b.step - lo)
                one = self.found[b] = {
                    "block": k, **(name["units"][event[b]] if "units" in name else {"kind": "unread", "why": name["unread"]}),
                    # the value the last replay kept is the interior's: the same call's, at the same place, with its digest
                    "committed": b.unit < at["n"] and value_of(index, at, rows[at["at"] + b.unit]) == value[b]}
                if value[b][2]:
                    one["unhashed"] = UNHASHED.get(value[b][2], f"kind {value[b][2]}")
                if one["kind"] == "wire":
                    one |= held_value(name.get("values", {}).get(f"{event[b]}:{value[b][1]}"), value[b],
                                      interior[b.rank], step_of(first[b.rank][0], b.step - lo)["first"], b.step - lo)
                if one["kind"] != "call":
                    continue
                got = second["units"].get(event[b], {}) if "units" in second else {"why": second["unread"]}
                one |= {x: got[x] for x in ("why", "twin") if x in got}
                if "inputs" in got and one["committed"]:
                    out[b] = (got["inputs"], got["outputs"])
        return out

    def materialize_io(self, blocks: Iterable[Block]) -> dict[Block, tuple[Values, Values]]:
        """Each of ``blocks`` with its input and its output values (the module's docstring): a stage-one block's from
        storage, a stage-two block's from replays of the stage-one block that holds it, but for one that is no Call
        or whose values the replays do not hold (`found`)."""
        blocks = list(blocks)
        one = [b for b in blocks if isinstance(b, StageOne)]
        windows = self.windows(b.boundary for b in one)
        out: dict[Block, tuple[Values, Values]] = {b: self._stage_one(windows[b.boundary]) for b in one}
        two = [b for b in blocks if isinstance(b, StageTwo)]
        if two:
            out.update(self._stage_two(two))
        return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:     # another user's process, alive
        return True
    return True


def _send(job: Callable[[dict[str, Any]], dict[str, Any]], arg: dict[str, Any], to: Any) -> None:
    import faulthandler
    import traceback

    faulthandler.enable()   # a process that a signal ends says where it was: files, lines and names, no value
    try:
        to.send((True, job(arg)))
    except Exception:
        to.send((False, traceback.format_exc()))   # raised again in the process that started this one
        raise
    finally:
        to.close()


def _bounded(job: Callable[[dict[str, Any]], dict[str, Any]], jobs: list[dict[str, Any]], workers: int,
             limit_s: float | None, context: str = "spawn") -> list[dict[str, Any]]:
    """``job`` on each of ``jobs``, a process each and ``workers`` at a time, in the jobs' order: a job's result, or,
    of one that took over ``limit_s`` seconds (None: no limit) or whose process ended without one (killed for its
    memory, say), ``unread`` with why. A job that raises is raised here."""
    import multiprocessing
    from multiprocessing.connection import wait

    ctx = multiprocessing.get_context(context)
    out: list[Any] = [None] * len(jobs)
    waiting, running = list(range(len(jobs)))[::-1], {}
    while waiting or running:
        while waiting and len(running) < workers:
            i = waiting.pop()
            here, there = ctx.Pipe(duplex=False)
            process = ctx.Process(target=_send, args=(job, jobs[i], there), daemon=True)
            process.start()
            there.close()
            running[here] = (i, process, time.monotonic())
        now = time.monotonic()
        left = None if limit_s is None else max(0.0, min(t + limit_s - now for _, _, t in running.values()))
        for conn in wait(list(running), timeout=left):
            i, process, t = running.pop(conn)
            try:
                ok, got = conn.recv()
            except EOFError:
                process.join()
                ok, got = True, {"unread": f"the fold's process ended with code {process.exitcode} and no result",
                                 "fold_s": time.monotonic() - t}
            process.join()
            conn.close()
            if not ok:
                for _, other, _ in running.values():
                    other.kill()
                raise RuntimeError(f"a fold raised:\n{got}")
            out[i] = got
        now = time.monotonic()
        for conn, (i, process, t) in list(running.items()):
            if limit_s is not None and now - t >= limit_s:
                process.kill()
                process.join()
                conn.close()
                del running[conn]
                out[i] = {"unread": f"the fold was stopped after {limit_s:.0f} s", "fold_s": now - t}
    return out


def _before(w: Mapping[str, Any], step: int) -> list[dict[str, Any]]:
    """Each request of the stage-one block ``w`` with the token ids it had before step ``step``: its prompt and the
    tokens it had emitted, under the id a recording names it by (`engine_driver.external_id`), with its seed, how
    it samples (`_sampled`) and how many tokens it had emitted (`emitted`)."""
    from verity_vllm.engine.engine_driver import external_id

    had = {h["id"]: (h, [*h["prompt"], *h["tokens"]]) for h in (*w["held"], *w["arrivals"])}
    for s in sorted(w["steps"]):
        if s >= step:
            break
        for rid, ids in w["steps"][s]["tokens"].items():
            had[rid][1].extend(ids)
    return [{"request_id": external_id(rid), "prompt_token_ids": ids, "seed": r["sampling"].get("seed"), **_sampled(r["sampling"]),
             "emitted": len(ids) - len(r["prompt"])} for rid, (r, ids) in had.items()]


def _sampled(s: Mapping[str, Any]) -> dict[str, Any]:
    """How a request of the advice samples, as a run header's request record states it: what `_params` gives the
    replay's engine."""
    return {"temperature": float(s.get("temperature", 0.0)), "top_p": float(s.get("top_p", 1.0)), "top_k": int(s.get("top_k", 0) or 0)}


def _params(r: Mapping[str, Any]) -> Any:
    """vLLM's sampling parameters of a request of the advice, as a replay gives them to its engine."""
    from vllm import SamplingParams

    s = r["sampling"]
    off = {k: s[k] for k, neutral in UNAPPLIED.items() if s.get(k) is not None and s[k] not in neutral
           and (k != "stop_token_ids" or s.get("ignore_eos"))}
    if off:
        raise RuntimeError(f"{r['id']} was served with {off}, which a replay does not give its engine")
    return SamplingParams(n=1, temperature=s.get("temperature", 0.0), top_p=s.get("top_p", 1.0), top_k=s.get("top_k", 0),
                          seed=s.get("seed"), max_tokens=s.get("max_tokens"), ignore_eos=bool(s.get("ignore_eos")),
                          detokenize=False)


def _first(w: Mapping[str, Any], got: Mapping[str, Any]) -> dict[str, Any]:
    """Where a replay first leaves the served block ``w`` (``first``), and nothing where its steps are the served
    ones: the step, counted from the block's first, how many tokens the served step ran of each of its requests
    (``scheduled``), each field of its record that differs (`STEP_FIELDS`), served and replayed, and whether the
    tokens it emitted do, which are named and never given."""
    for s in sorted({*w["steps"], *got["steps"]}):
        a, b = w["steps"].get(s, {}), got["steps"].get(s, {})
        fields = {f: {"served": a.get(f), "replayed": b.get(f)} for f in STEP_FIELDS if a.get(f) != b.get(f)}
        tokens = "tokens" in b and a.get("tokens") != b["tokens"]
        if fields or tokens:
            return {"first": {"step": s - w["lo"], "scheduled": [int(r[2]) for r in a.get("rows", ())],
                              "fields": fields, "tokens": tokens}}
    return {}


def _differs(w: Mapping[str, Any], got: Mapping[str, Any]) -> list[str]:
    """Where a replay (`window_rerun.Rerun.window`'s result) is not the served block ``w``: of its steps' rows, its
    tokens, and its closing boundary (the step it falls before, the requests open there, their generators, the cache's
    index, which boundary holds each cached block's pages, and on every rank the K/V rows), those that differ."""
    served, closing = w["closing"], json.loads((Path(got["closing_dir"]) / "index.json").read_text())
    out = []
    if {s: r["rows"] for s, r in w["steps"].items()} != {s: r["rows"] for s, r in got["steps"].items()}:
        out.append("steps")
    if {rid: t for rid, t in w["tokens"].items() if t} != {rid: t for rid, t in got["tokens"].items() if t}:
        out.append("tokens")
    for name in ("held", "generators", "from", "pool"):
        if served[name] != closing[name]:
            out.append(f"closing {name}")
    if served["at"]["before_step"] != closing["at"]["before_step"]:
        out.append("closing step")
    ranks = (got["closing"]["against"] or {}).get("ranks")
    if not ranks or any(r["differing"] for r in ranks):
        out.append("closing K/V")
    return out
