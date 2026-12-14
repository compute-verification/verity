"""The vLLM adapter's interface to Verity's prover: what it registers, and each epoch's advice, circuit description and
values. Only the prover's code calls it; the adapter commits, samples, proves and decides nothing.

    adapter = Adapter(directory, phi, checkpoint, second=...)
    adapter.registration                 # the compiler, by digest; the registered values and the ranks holding each
    epoch = adapter.open_epoch()
    epoch.advice.more()                  # the advice appended since the last call: everything the compiler reads
    epoch.circuit.more()                 # the circuit description appended since: compiler(advice)
    epoch.close()                        # serving stops appending at its next boundary
    epoch.rematerialize_io(blocks)       # {block: (inputs, outputs)}
    epoch.release()                      # deletes what the adapter kept of the epoch's values

An epoch is a stored record, a directory another process reads too: the serving engine core writes its advice and the
K/V cache at each boundary there (`pipeline.epoch_plugin`, under vLLM's own server), and `Epoch.circuit` compiles the
advice into the description beside it (`pipeline.epoch_circuit`), in the caller's process and never on the engine's
thread. One engine core records one epoch.

A stage-one block (`StageOne`) is the engine steps between two boundaries. Its values come from storage: in, the K/V
cache at its first boundary (the cache's index, and for each cached block the boundary whose pages hold its rows: the
output of an earlier block), the requests open there (each with its prompt, its sampling, the tokens it has emitted
and its sampler's state) and the requests that arrive in it; out, the K/V pages it wrote, the cache's index at its
last boundary, the tokens it emitted and the requests open there.

A stage-two block (`StageTwo`) is one kernel call: a unit of a template of the description, on one rank. Its values,
the call's operands and results, come from a replay on a second engine (`pipeline.window_rerun`), started once: for
each stage-one block that holds a named call, the engine loads the K/V cache at its first boundary, runs its steps as
the advice has them and records the steps that hold one (`check.match.recorded` reads the calls back). A replay whose
tokens or whose K/V at the last boundary are not the served ones is refused. A unit whose call the replay's record
does not hold (the engine launched no such call at its place) gets no values: `Epoch.missed` says why.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verity_vllm.pipeline import epoch_plugin as plugin
from verity_vllm.pipeline.epoch_circuit import Compiler
from verity_vllm.program.predict.phi import Phi

__all__ = ["Adapter", "Block", "Epoch", "Log", "Registration", "StageOne", "StageTwo", "Values"]

#: a block's input or output values by name: an array of words (K/V rows, a call's operand or result) or, for what the
#: engine holds as a record (the requests, the cache's index), a JSON value
Values = dict[str, Any]
#: the directory of an epoch's recorded replays, which hold request values, and in a replay's, what it took
RECORDED, REPLAY = "recorded", "replay.json"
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
    """An interior stage-two block: unit ``unit`` of the description's template ``template`` on rank ``rank``, one
    kernel call."""

    rank: int
    template: int
    unit: int


Block = StageOne | StageTwo


@dataclass(frozen=True)
class Registration:
    """What is registered before an epoch: the compiler by ``compiler``, the SHA-512 of the engine it compiles for
    (`Phi`) and of its code's files, and the registered values, each file of the checkpoint's weights with the ranks
    whose cards hold a share of it."""

    compiler: str
    values: Mapping[str, tuple[Path, tuple[int, ...]]]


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
    compiler."""

    def __init__(self, path: Path, advice: Log | None, compiler: Compiler | None) -> None:
        super().__init__(path)
        self._advice, self._compiler = advice, compiler
        if compiler is not None:
            path.write_bytes(b"")

    def compile(self) -> None:
        if self._compiler is None or self._advice is None:
            return
        records = self._advice.more()
        if records:
            with self.path.open("a") as f:
                for r in records:
                    for out in self._compiler.feed(r):
                        f.write(json.dumps(out, separators=(",", ":")) + "\n")

    def more(self) -> list[dict[str, Any]]:
        self.compile()
        return super().more()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        self.compile()
        return super().__iter__()


def _compiler_files() -> list[Path]:
    package = Path(__file__).resolve().parent
    return sorted([package / "pipeline" / "epoch_circuit.py", *(package / "program" / "predict").glob("*.py")])


class Adapter:
    """vLLM, attached to Verity's prover: ``directory`` is the one its serving engine core records its epoch in
    (``VERITY_EPOCH``'s ``dir``), ``phi`` the engine it serves with, ``checkpoint`` the directory of its weights, and
    ``second(header)`` builds the second engine for replays, a `pipeline.window_rerun.Rerun` over an engine built as
    the served one (``header``: the advice's first record, the served engine's configuration) that executes eagerly.
    With ``roots`` a replay's recording holds the second engine's weights and buffers beside the calls' values, which
    evaluating a recorded call's Definition reads (`check.match.recorded.Recorded.evaluate`)."""

    def __init__(self, directory: Path, phi: Phi, checkpoint: Path, *,
                 second: Callable[[dict[str, Any]], Any] | None = None, roots: bool = False) -> None:
        self.dir, self.phi, self.checkpoint, self.second = Path(directory), phi, Path(checkpoint), second
        self.roots = roots
        self._epoch: Epoch | None = None

    @property
    def registration(self) -> Registration:
        h = hashlib.sha512(json.dumps(self.phi.to_json(), sort_keys=True, separators=(",", ":")).encode())
        package = Path(__file__).resolve().parent
        for p in _compiler_files():
            h.update(str(p.relative_to(package)).encode() + b"\0" + p.read_bytes())
        ranks = tuple(range(int(self.phi.tp["world"])))
        return Registration(h.hexdigest(), {p.name: (p, ranks) for p in sorted(self.checkpoint.glob("*.safetensors"))})

    def open_epoch(self) -> Epoch:
        """The epoch the serving engine core records. An engine core records one."""
        if self._epoch is not None:
            raise RuntimeError("the serving engine core records one epoch, and it is open: a second epoch needs an "
                               "engine core of its own")
        self._epoch = Epoch(self.dir, Compiler(self.phi), self)
        return self._epoch


class Epoch:
    """One epoch's record in ``directory`` (the module's docstring). With ``compiler``, reading `circuit` compiles the
    advice appended since; without, it reads what another process compiled. ``adapter`` gives a replay its second
    engine and the model it folds a recording under. ``replays`` holds, for each stage-one block replayed, what its
    replay took, and ``calls``, for each stage-two block rematerialized, its replay's recording as read back
    (`check.match.recorded.Recorded`) with the call in it."""

    def __init__(self, directory: Path, compiler: Compiler | None = None, adapter: Adapter | None = None) -> None:
        self.dir, self.adapter = Path(directory), adapter
        self.dir.mkdir(parents=True, exist_ok=True)
        self.advice = Log(self.dir / plugin.ADVICE)
        self.circuit: Log = _Compiled(self.dir / plugin.CIRCUIT, Log(self.dir / plugin.ADVICE) if compiler else None,
                                      compiler)
        self.replays: dict[int, dict[str, Any]] = {}
        self.calls: dict[StageTwo, tuple[Any, dict[str, Any]]] = {}
        self.missed: dict[StageTwo, str] = {}
        self._second: Any = None

    def close(self) -> None:
        """Ask serving to stop appending: its engine core takes the epoch's last boundary at its next step."""
        (self.dir / plugin.CLOSE).touch()

    @property
    def closed(self) -> bool:
        """Whether serving has stopped appending: the advice ends with its ``close``."""
        path = self.advice.path
        if not path.is_file():
            return False
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 256))
            tail = f.read()
        last = tail[:-1].rsplit(b"\n", 1)[-1] if tail.endswith(b"\n") else b""
        return last.startswith(b"{") and json.loads(last).get("kind") == "close"

    def release(self) -> None:
        """Delete what the adapter kept of the epoch's values: the K/V at each boundary, the advice, which holds every
        token, and the replays' records. The description, which holds none, stays."""
        if not self.closed:
            raise RuntimeError("the epoch is open: its engine core still appends to it")
        for name in (plugin.BOUNDARIES, RECORDED, plugin.CUT):
            shutil.rmtree(self.dir / name, ignore_errors=True)
        self.advice.path.unlink(missing_ok=True)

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
        for r in self.advice:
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

    def units(self, blocks: Iterable[StageTwo]) -> dict[StageTwo, dict[str, Any]]:
        """Where the description puts each of ``blocks``, read in one pass over it: the engine step that holds the unit
        (``step``), its place among that step's units of its template (``place``), the stage-one block the step is
        in (``block``) and the template's record (``template``)."""
        want: dict[int, list[StageTwo]] = {}
        for b in set(blocks):
            want.setdefault(b.template, []).append(b)
        templates: dict[int, dict[str, Any]] = {}
        out: dict[StageTwo, dict[str, Any]] = {}
        for r in self.circuit:
            if r["kind"] == "template":
                templates[r["template"]] = r
            elif r["kind"] == "step":
                for t, n, at in r["units"]:
                    for b in want.get(t, ()):
                        if at <= b.unit < at + n:
                            out[b] = {"step": r["step"], "place": b.unit - at, "block": r["block"],
                                      "template": templates[t]}
        if missing := [b for bs in want.values() for b in bs if b not in out]:
            raise LookupError(f"the description holds no unit {missing[0].unit} of template {missing[0].template}")
        return out

    def _replay(self, w: Mapping[str, Any], steps: list[int]) -> tuple[Path, int]:
        """Replay the stage-one block ``w`` (`windows`) on the second engine, recording ``steps``: the directory its
        ranks' records are in, and the first step they hold. Refused where the replay's tokens or its closing boundary
        are not the served ones. A replay the epoch already holds the records of, ``steps`` among its own, is not run
        again."""
        from verity_vllm.pipeline.window_rerun import Arrival, Window

        adapter = self.adapter
        k = w["boundary"]
        into = self.dir / RECORDED / f"block-{k}"
        if (into / REPLAY).is_file():
            took = json.loads((into / REPLAY).read_text())
            if (not took["differs"] and set(steps) <= set(took["recorded"])
                    and took["roots"] >= (adapter is not None and adapter.roots)):
                self.replays[k] = took
                return into, took["recorded"][0]
        if adapter is None or adapter.second is None:
            raise RuntimeError("a stage-two block's values come from a replay, and this epoch was given no second engine")
        if self._second is None:
            self._second = adapter.second(w["header"])
        shutil.rmtree(into, ignore_errors=True)
        got = self._second.window(Window(
            opening=w["dir"], lo=w["lo"], hi=w["hi"], empty=w["empty"],
            held={h["id"]: (h["prompt"], _params(h), h["tokens"]) for h in w["held"]},
            arrivals=[Arrival(a["id"], a["prompt"], _params(a), a["before_step"], a["after_empty"], a["reset_before"])
                      for a in w["arrivals"]],
            closing=w["closing_dir"], record=steps, into=into, roots=adapter.roots))
        differs = _differs(w, got)
        self.replays[k] = {"steps": w["hi"] - w["lo"], "recorded": steps, "load_s": got["load_s"], "wall_s": got["wall_s"],
                           "compare_s": got["compare_s"], "differs": differs, "roots": adapter.roots,
                           "recorded_ranks": got["recorded"]["ranks"] if got["recorded"] else None}
        into.mkdir(parents=True, exist_ok=True)
        (into / REPLAY).write_text(json.dumps(self.replays[k]))
        if differs:
            raise RuntimeError(f"the replay of the stage-one block boundary {k} opens is not the served one, in its "
                               f"{', '.join(differs)}: its values are not the epoch's")
        return into, steps[0]

    def _stage_two(self, blocks: list[StageTwo]) -> dict[Block, tuple[Values, Values]]:
        from verity_vllm.check.match.recorded import Unreadable, fold_recording

        adapter = self.adapter
        if adapter is None:
            raise RuntimeError("a stage-two block's values come from a replay, and this epoch was given no adapter")
        where = self.units(blocks)
        for b, u in where.items():
            if "gap" in u["template"]:
                raise LookupError(f"template {b.template} ({u['template']['what']}) has no circuit: {u['template']['gap']}")
        by_block: dict[int, list[StageTwo]] = {}
        for b, u in where.items():
            by_block.setdefault(u["block"], []).append(b)
        phi, out = adapter.phi, {}
        windows = self.windows(by_block)
        for k, mine in sorted(by_block.items()):
            w = windows[k]
            steps = sorted({where[b]["step"] for b in mine})
            into, first = self._replay(w, steps)
            kv = w["header"]["config"].get("kv_cache_dtype", "auto")
            for rank in sorted({b.rank for b in mine}):
                t = time.monotonic()
                # a rank's record is folded at the steps of its own units alone
                asked = sorted({where[b]["step"] - first for b in mine if b.rank == rank})
                try:
                    rec = fold_recording(into / f"rank{rank}", role=str(phi.model.get("role") or phi.model.get("repo")),
                                         hf_config=phi.hf_config, world=int(phi.tp["world"]), rank=rank, kv_cache_dtype=kv,
                                         repo=phi.model.get("repo"), revision=phi.model.get("revision"),
                                         target=phi.target_profile().to_json(), requests=_before(w, first), steps=asked)
                except Unreadable as e:
                    self.missed.update({b: str(e) for b in mine if b.rank == rank})
                    continue
                finally:
                    self.replays[k].setdefault("fold_s", {})[rank] = time.monotonic() - t
                for b in mine:
                    if b.rank != rank:
                        continue
                    u = where[b]
                    name = u["template"]["ids"][rank] if "ids" in u["template"] else u["template"]["id"]
                    try:
                        call = rec.call(u["step"] - first, name, u["place"])
                        operands, results = rec.io(call)
                    except LookupError as e:
                        self.missed[b] = str(e)
                        continue
                    self.calls[b] = (rec, call)
                    out[b] = ({f"operand{i}": x for i, x in operands.items()},
                              {f"result{i}": x for i, x in results.items()})
        return out

    def rematerialize_io(self, blocks: Iterable[Block]) -> dict[Block, tuple[Values, Values]]:
        """Each of ``blocks`` with its input and its output values (the module's docstring): a stage-one block's from
        storage, a stage-two block's from a replay of the stage-one block that holds it, but for one the replay's
        record holds no call of (`missed`)."""
        blocks = list(blocks)
        one = [b for b in blocks if isinstance(b, StageOne)]
        windows = self.windows(b.boundary for b in one)
        out: dict[Block, tuple[Values, Values]] = {b: self._stage_one(windows[b.boundary]) for b in one}
        two = [b for b in blocks if isinstance(b, StageTwo)]
        if two:
            out.update(self._stage_two(two))
        return out


def _before(w: Mapping[str, Any], step: int) -> list[dict[str, Any]]:
    """Each request of the stage-one block ``w`` with the token ids it had before step ``step``: its prompt and the
    tokens it had emitted, under the id a recording names it by (`engine_driver.external_id`)."""
    from verity_vllm.engine.engine_driver import external_id

    had = {h["id"]: (h, [*h["prompt"], *h["tokens"]]) for h in (*w["held"], *w["arrivals"])}
    for s in sorted(w["steps"]):
        if s >= step:
            break
        for rid, ids in w["steps"][s]["tokens"].items():
            had[rid][1].extend(ids)
    return [{"request_id": external_id(rid), "prompt_token_ids": ids, "seed": r["sampling"].get("seed")}
            for rid, (r, ids) in had.items()]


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
