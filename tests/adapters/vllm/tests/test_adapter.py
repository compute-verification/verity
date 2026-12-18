"""The adapter's interface (`verity_vllm.adapter`) on an epoch's record written by hand as the engine core's plugin
writes one: the advice of two requests over two stage-one blocks, each boundary's index, and K/V pages copied out of
`test_carried_pool`'s workers. A replay is a stand-in for `window_rerun.Rerun`, and its recordings' readers stand-ins
for `check.match.recorded`'s."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("torch")

from tests import fake_vllm
from tests.pipeline.test_carried_pool import BLOCK_BYTES, edge_dir, rows_of, worker
from verity_vllm import adapter as A
from verity_vllm.engine import step_trace as ST
from verity_vllm.pipeline import carried_pool as P
from verity_vllm.pipeline import epoch_plugin as EP
from verity_vllm.program.predict.epoch_circuit import Compiler
from verity_vllm.program.predict.step_needs import workload_phi
from verity_vllm.records import schema_ids as IDS

CLASS_G_ROW = "glm53__fp8__h200__tp8__b8__i256__o32__mixed-arrivals__greedy__eager"
GREEDY = {"temperature": 0.0, "max_tokens": 3}
SEEDED = {"temperature": 0.7, "top_p": 0.95, "seed": 3, "max_tokens": 4}
PROMPT_A, PROMPT_B = list(range(100, 140)), list(range(200, 208))
ADVICE = [
    {"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": {"kv_cache_dtype": "fp8_ds_mla"}},
    {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 40, "sampling": GREEDY, "prompt": PROMPT_A},
    {"kind": "boundary", "boundary": 0, "before_step": 0},
    {"kind": "step", "step": 0, "rows": [["a", 0, 40]], "emitted": {"a": 1}, "tokens": {"a": [7]}, "finished": {}},
    {"kind": "reset", "before_step": 1},
    {"kind": "arrive", "request": "b", "before_step": 1, "prompt_len": 8, "sampling": SEEDED, "prompt": PROMPT_B},
    {"kind": "step", "step": 1, "rows": [["a", 40, 1], ["b", 0, 8]], "emitted": {"a": 1, "b": 1},
     "tokens": {"a": [8], "b": [20]}, "finished": {}},
    {"kind": "boundary", "boundary": 1, "before_step": 2},
    {"kind": "step", "step": 2, "rows": [["a", 41, 1], ["b", 8, 1]], "emitted": {"a": 1, "b": 1},
     "tokens": {"a": [9], "b": [21]}, "finished": {"a": {"reason": "length"}}},
    {"kind": "step", "step": 3, "rows": [["a", 42, 1], ["b", 9, 1]], "emitted": {"b": 1}, "tokens": {"b": [22]},
     "finished": {}},
    {"kind": "step", "step": 4, "rows": [["b", 10, 1]], "emitted": {"b": 1}, "tokens": {"b": [23]},
     "finished": {"b": {"reason": "length"}}},
    {"kind": "boundary", "boundary": 2, "before_step": 5},
    {"kind": "close", "before_step": 5}]
HELD = [[{"id": "a", "n": 0, "status": "WAITING", "preemptions": 0}],
        [{"id": "a", "n": 2, "status": "PREEMPTED", "preemptions": 1}, {"id": "b", "n": 1, "status": "PREEMPTED", "preemptions": 1}],
        []]
COPIED, FROM = [[], [1, 2], [3]], [{}, {"1": [1, 2]}, {"1": [1], "2": [3]}]


@pytest.fixture(scope="module")
def phi():
    return workload_phi(CLASS_G_ROW, "GLM53")


def served(d: Path, upto: int = len(ADVICE), split: bool = False) -> list[NS]:
    """The epoch's record in ``d``, its advice as far as record ``upto``, and the two ranks whose K/V its pages are of.
    ``split``: recorded as the plugin records it, the advice and the request values apart (`step_trace.split`); else
    as one log, as an epoch recorded before them was."""
    d.mkdir(parents=True, exist_ok=True)

    def line(r: dict) -> str:
        return json.dumps(r, separators=(",", ":")) + "\n"
    if split:
        parts = [ST.split(r) for r in ADVICE[:upto]]
        (d / EP.ADVICE).write_text("".join(line(a) for a, _ in parts))
        (d / EP.VALUES).write_text("".join(line(v) for _, v in parts if v is not None))
    else:
        (d / EP.ADVICE).write_text("".join(line(r) for r in ADVICE[:upto]))
    ws = [worker(r, 2) for r in range(2)]
    steps = [r["before_step"] for r in ADVICE if r["kind"] == "boundary"]
    for k in range(3):
        ranks = [P.copy_out(w, edge_dir(d / EP.BOUNDARIES, k), COPIED[k], [], False) for w in ws]
        for w in ws:
            P.flush(w)
        (d / EP.BOUNDARIES / f"edge-{k}" / "index.json").write_text(json.dumps({
            "edge": k, "step": steps[k], "at": {"before_step": steps[k], "after_empty": 0}, "held": HELD[k],
            "preempted": sorted(h["id"] for h in HELD[k]), "generators": {"b": [3, 4]} if k == 1 else {},
            "rows": {"shard": False, "ranks": [{x: v for x, v in r.items() if x != "generators"} for r in ranks]},
            "from": FROM[k], "pool": {"blocks": 8, "free": [4, 5, 6, 7], "cache": k}}))
    return ws


def test_a_log_gives_the_whole_records_appended_since_the_last_read(tmp_path: Path) -> None:
    log = A.Log(tmp_path / "log.jsonl")
    assert log.more() == [] and list(log) == []
    with log.path.open("a") as f:
        f.write('{"a":1}\n{"a":2}\n{"a"')
        f.flush()
        assert log.more() == [{"a": 1}, {"a": 2}] and log.more() == []
        f.write(':3}\n')
    assert log.more() == [{"a": 3}] and list(log) == [{"a": 1}, {"a": 2}, {"a": 3}]


def test_the_circuit_is_the_compiler_on_the_advice_as_far_as_it_has_grown(tmp_path: Path, phi) -> None:
    served(tmp_path, upto=4)
    epoch = A.Epoch(tmp_path, Compiler(phi))
    first = epoch.circuit.more()
    assert first[0]["kind"] == "header" and [r["step"] for r in first if r["kind"] == "step"] == [0]
    assert epoch.circuit.more() == []
    served(tmp_path)
    rest = epoch.circuit.more()
    assert [(r["step"], r["block"]) for r in rest if r["kind"] == "step"] == [(1, 0), (2, 1), (3, 1), (4, 1)]
    assert [len(r) for r in (epoch.advice.more(), epoch.advice.more())] == [len(ADVICE), 0]
    reader = A.Epoch(tmp_path)
    assert list(reader.circuit) == first + rest and reader.circuit.more() == first + rest


def test_a_stage_one_blocks_values_are_read_from_storage(tmp_path: Path) -> None:
    ws = served(tmp_path)
    epoch = A.Epoch(tmp_path)
    got = epoch.materialize_io([A.StageOne(0), A.StageOne(1)])
    ins, outs = got[A.StageOne(0)]
    assert ins["kv/index"]["cache"] == 0 and ins["kv/from"] == {} and ins["preempted"] == ["a"]
    assert ins["requests"] == [{"id": "a", "prompt": PROMPT_A, "sampling": GREEDY, "tokens": [], "n": 0,
                                "status": "WAITING", "preemptions": 0, "generator": None}]
    assert ins["arrivals"] == [{"id": "b", "prompt": PROMPT_B, "sampling": SEEDED, "tokens": [], "before_step": 1,
                                "after_empty": 0, "reset_before": True}]
    assert outs["tokens"] == {"a": [7, 8], "b": [20]} and outs["kv/from"] == {"1": [1, 2]} and outs["kv/index"]["cache"] == 1
    assert outs["requests"] == [{**HELD[1][0], "generator": None}, {**HELD[1][1], "generator": [3, 4]}]
    for rank in range(2):
        assert outs[f"kv/rank{rank}/blocks"].tolist() == [1, 2]
        assert outs[f"kv/rank{rank}/part0"].shape == (2, BLOCK_BYTES)
        assert outs[f"kv/rank{rank}/part0"].tobytes() == rows_of(ws[rank])[[1, 2]].numpy().tobytes()
    ins, outs = got[A.StageOne(1)]
    assert [(r["id"], r["tokens"], r["generator"]) for r in ins["requests"]] == [("a", [7, 8], None), ("b", [20], [3, 4])]
    assert ins["kv/from"] == {"1": [1, 2]} and ins["arrivals"] == []
    assert outs["tokens"] == {"a": [9], "b": [21, 22, 23]} and outs["requests"] == []
    assert outs["kv/rank1/blocks"].tolist() == [3] and outs["kv/from"] == {"1": [1], "2": [3]}
    with pytest.raises(LookupError, match="the epoch holds no boundary 3"):
        epoch.materialize_io([A.StageOne(2)])


def test_an_epoch_recorded_as_advice_and_values_apart_reads_and_compiles_as_one_recorded_as_one_log(tmp_path: Path, phi) -> None:
    """The advice holds no request value, and the adapter joins the values back where a block's ports need them."""
    served(tmp_path / "one")
    served(tmp_path / "two", split=True)
    one, two = A.Epoch(tmp_path / "one", Compiler(phi)), A.Epoch(tmp_path / "two", Compiler(phi))
    assert list(two.records()) == [{**r, "advice": IDS.EPOCH_ADVICE_SCHEMA} if r["kind"] == "header" else
                                   {**r, "finished": {k: {**f, "stop_reason": None} for k, f in r["finished"].items()}}
                                   if r["kind"] == "step" else r for r in ADVICE]
    assert not any({"prompt", "tokens", "sampling"} & set(r) for r in two.advice)
    assert list(two.circuit) == list(one.circuit)
    # the advice's length is the advice apart from its values, however the epoch was recorded
    assert one.circuit.read_bits == two.circuit.read_bits == 8 * two.advice.path.stat().st_size
    assert one.advice.path.stat().st_size > two.advice.path.stat().st_size
    blocks = [A.StageOne(0), A.StageOne(1)]
    got, want = two.materialize_io(blocks), one.materialize_io(blocks)
    for b in blocks:
        assert got[b][0] == want[b][0] and got[b][1]["tokens"] == want[b][1]["tokens"]
    two.release_values()
    assert not two.values.path.exists() and list(two.advice) == list(A.Epoch(tmp_path / "two").advice)


RANKS, VALUES, BEFORE = 8, 3, 1000


def digests(d: Path, rank: int, steps: list[int], lo: int, off: int = 0, base: int = 0) -> None:
    """A rank's digests in ``d`` as a capture writes them (`observe.capture`), of ``steps`` of a window whose first is
    ``lo``: `VALUES` values a step, value j of step s the call ``base`` + 100 s + j's, its digest of the rank, the
    step, j and ``off``."""
    from verity_vllm.observe import digests as C

    d.mkdir(parents=True, exist_ok=True)
    rows = np.zeros(VALUES * len(steps), C.DIGEST)
    for i, s in enumerate(steps):
        for j in range(VALUES):
            rows[VALUES * i + j] = (base + 100 * s + j, 0, 0, 4, np.frombuffer(hashlib.sha512(f"{rank}/{s}/{j}/{off}".encode()).digest(), np.uint8))
    rows.tofile(d / C.DIGESTS)
    (d / C.DIGEST_INDEX).write_text(json.dumps({"paths": ["outs"], "steps": [
        {"step": s - lo, "at": VALUES * i, "n": VALUES, "first": base + 100 * s, "next": base + 100 * s + VALUES,
         "signature": f"{s % 2:032x}", "unhashed": 0, "bytes": 4 * VALUES}
        for i, s in enumerate(steps)]}))


class Second:
    """`window_rerun.Rerun` as an epoch drives it: each window it is handed, with the digests its observers write, and
    a replay that is the served block but for ``tokens``; ``off`` is what a replay that keeps values hashes them
    with. A replay that logs steps has counted `BEFORE` calls more before each than the one that logs none, and one
    that keeps values ``shift`` more."""

    def __init__(self, tokens: dict | None = None) -> None:
        self.windows, self.tokens, self.off, self.shift, self.uninstalled = [], tokens, 0, 0, False

    def uninstall(self) -> None:
        self.uninstalled = True

    def window(self, w) -> dict:
        self.windows.append(w)
        steps = {r["step"]: {k: v for k, v in r.items() if k != "tokens"} for r in ADVICE
                 if r["kind"] == "step" and w.lo <= r["step"] < w.hi}
        tokens: dict[str, list[int]] = {}
        for r in ADVICE:
            if r["kind"] == "step" and w.lo <= r["step"] < w.hi:
                for rid, ids in r["tokens"].items():
                    tokens.setdefault(rid, []).extend(ids)
        if w.digest:
            for rank in range(RANKS):
                digests(w.into / f"rank{rank}", rank, sorted(steps) if w.digest is True else list(w.digest), w.lo,
                        self.off if w.record else 0, 0 if w.digest is True else BEFORE + (self.shift if w.record else 0))
        return {"load_s": 1.0, "wall_s": 2.0, "compare_s": 0.5, "steps": steps, "tokens": self.tokens or tokens,
                "closing": {"against": {"ranks": [{"rank": 0, "differing": 0}, {"rank": 1, "differing": 0}]}},
                "closing_dir": w.closing,
                "recorded": {"steps": list(w.record), "ranks": [{"rank": r, "steps": ["a request's"]} for r in range(RANKS)]}}


@pytest.fixture
def replayed(tmp_path: Path, phi, monkeypatch: pytest.MonkeyPatch):
    """The epoch with a second engine, and readers of its recordings (`check.match.recorded`'s jobs) under which a
    value's call folds to two Calls where its id is even, and is a gap where it is odd; a Call's operand is its rank,
    its step and which of the two it is."""
    fake_vllm.install(monkeypatch).set("vllm:SamplingParams", lambda **kw: NS(**kw))
    served(tmp_path)
    jobs = []

    def units(job: dict) -> dict:
        return {e: {"kind": "call", "op": "aten.mm", "definition": "Gemm_v1{N=2}", "of": 2} if e % 2 == 0 else
                {"kind": "gap", "op": "a.kernel", "why": "no Definition"} for e, _ in job["units"]}

    def name_calls(job: dict) -> dict:
        jobs.append(("name", job))
        return {"units": units(job), "wanted": {e: {"outs": [[0, [1], [1], "uint8"]]} for e, _ in job["units"] if e % 2 == 0},
                "template": {"sha256": f"t{job['step']}", "units": 4}, "fold_s": 0.25}

    def read_calls(job: dict) -> dict:
        jobs.append(("read", job))
        got = units(job)
        for e, pick in job["units"]:
            if e % 2 == 0:
                got[e] |= {"inputs": {"operand1": np.array([job["fold"]["rank"], job["step"], pick % 2], np.uint64)},
                           "outputs": {"result0": np.array([1], np.uint64)}, "twin": {"compared": 1, "agree": True}}
        return {"units": got, "fold_s": 0.5}
    monkeypatch.setattr("verity_vllm.check.match.recorded.name_calls", name_calls)
    monkeypatch.setattr("verity_vllm.check.match.recorded.read_calls", read_calls)
    second = Second()
    adapter = A.Adapter(tmp_path, phi, tmp_path / "checkpoint", second=lambda header: second, evaluate=True)
    return NS(epoch=adapter.begin_epoch(), second=second, jobs=jobs, adapter=adapter)


def test_a_blocks_interior_is_every_value_its_steps_produced_by_digest_from_a_replay_that_keeps_none(replayed, tmp_path: Path) -> None:
    epoch = replayed.epoch
    interior = epoch.interior(1)
    warm, w = replayed.second.windows       # the block is run once, unobserved, before its first recorded replay
    assert (warm.lo, warm.hi, warm.into, warm.log, warm.digest, warm.held, warm.arrivals) == (2, 5, None, None, False, w.held, w.arrivals)
    assert (w.lo, w.hi, w.empty, list(w.record), list(w.log), w.digest, w.wanted) == (2, 5, 0, [], [], True, None)
    assert w.opening == tmp_path / EP.BOUNDARIES / "edge-1" and w.closing == tmp_path / EP.BOUNDARIES / "edge-2"
    assert w.into == tmp_path / A.RECORDED / "block-1" / A.INTERIOR and not w.arrivals
    assert {rid: (h[0], h[2]) for rid, h in w.held.items()} == {"a": (PROMPT_A, [7, 8]), "b": (PROMPT_B, [20])}
    assert (w.held["b"][1].seed, w.held["b"][1].top_p, w.held["b"][1].max_tokens) == (3, 0.95, 4)
    assert sorted(interior) == list(range(RANKS))
    index, rows = interior[5]
    assert [(x["step"], x["at"], x["n"]) for x in index["steps"]] == [(0, 0, 3), (1, 3, 3), (2, 6, 3)]
    assert rows["event"].tolist() == [200, 201, 202, 300, 301, 302, 400, 401, 402]
    assert rows[4]["digest"].tobytes() == hashlib.sha512(b"5/3/1/0").digest()
    took = epoch.replays[1][A.INTERIOR]
    assert took["differs"] == [] and took["steps"] == 3 and took["ranks"][0] == {"rank": 0}
    # an interior the epoch holds is read again, by an epoch without a second engine too
    assert epoch.interior(1) is interior and len(replayed.second.windows) == 2
    assert epoch.replays[1][A.WARM] == {"load_s": 1.0, "wall_s": 2.0, "compare_s": 0.5, "differs": []}
    later = A.Epoch(tmp_path, None, A.Adapter(tmp_path, replayed.adapter.phi, tmp_path / "checkpoint"))
    assert later.interior(1)[5][1].tobytes() == rows.tobytes()
    with pytest.raises(RuntimeError, match="no second engine"):
        later.interior(0)


def test_an_interior_of_some_of_a_blocks_steps_observes_those_alone_and_holds_the_blocks_stage_two_blocks(replayed) -> None:
    epoch = replayed.epoch
    with pytest.raises(LookupError, match="steps 4 to 5 are not all of the stage-one block boundary 1 opens, steps 2 up to 5"):
        epoch.interior(1, [5, 4])
    interior = epoch.interior(1, [4, 3, 4])
    w = replayed.second.windows[-1]
    assert (w.into.name, list(w.record), list(w.log), w.digest) == (A.INTERIOR, [], [], [3, 4])
    index, rows = interior[5]
    assert [(x["step"], x["at"], x["n"]) for x in index["steps"]] == [(1, 0, 3), (2, 3, 3)]
    assert rows[4]["digest"].tobytes() == hashlib.sha512(b"5/4/1/0").digest()
    # the interior the epoch last made of the block is the one its stage-two blocks are in
    assert epoch.interior(1) is interior and epoch.interior(1, [3, 4]) is interior and len(replayed.second.windows) == 2
    block = A.StageTwo(5, 4, 0)
    assert set(epoch.materialize_io([block])) == {block} and epoch.found[block]["committed"]
    assert [x.into.name for x in replayed.second.windows[2:]] == [A.LOGGED, A.KEPT]
    with pytest.raises(LookupError, match="the interior of the stage-one block boundary 1 opens does not hold step 2"):
        epoch.materialize_io([A.StageTwo(5, 2, 0)])
    # other steps asked for are another interior, from another replay
    assert [x["step"] for x in epoch.interior(1, [2])[0][0]["steps"]] == [0] and replayed.second.windows[-1].digest == [2]


def test_a_wires_value_is_held_to_its_sources_by_the_interiors_digests(replayed, monkeypatch: pytest.MonkeyPatch) -> None:
    """A wire computes nothing: its value is its source's, which the interior hashed too where it is a value of the step;
    of a source that is one of several, the value is held where it is one of them. A constant is held to the bytes of
    its call's arguments, and a value of no hold says why."""
    jobs = []

    def name_calls(job: dict) -> dict:
        jobs.append(job)
        first = job["records"][0][0]

        def step(at: int) -> dict:
            return {"of": "step", "event": first + at, "path": "outs"}
        sources = {(1, 1, 0): {"of": "weight"}, (1, 1, 1): {"of": None, "why": "a result of a call of no other tensor"},
                   (1, 1, 2): step(0), (1, 2, 2): step(0),
                   (1, 2, 0): {"of": "one of", "sources": [{"of": "before"}, step(2)]},
                   (1, 2, 1): {"of": "one of", "sources": [step(0), step(1)]},
                   (0, 1, 0): {"of": "one of", "sources": [{"of": "weight"}, {"of": "before"}]}}
        classes = {(0, 1, 1): {"kind": "constant", "as": "alloc", "digest": hashlib.sha512(b"0/3/1/0").hexdigest()},
                   (0, 1, 2): {"kind": "metadata", "as": "noop", "of": "the record", "digests": [hashlib.sha512(b"0").hexdigest()]},
                   (0, 2, 0): {"kind": "moved", "as": "move", "why": "a move across widths or dtypes, which no digest holds"}}
        rank = job["fold"]["rank"]
        return {"units": {e: {"kind": "wire", "op": "aten.copy_.default"} for e, _ in job["units"]},
                "values": {f"{e}:{p}": classes.get((rank, job["step"], e - first))
                           or {"kind": "wire", "as": "move", "source": sources[rank, job["step"], e - first]}
                           for e, p in job["values"]}, "wanted": {},
                "template": {"sha256": f"t{job['step']}", "units": 4}, "fold_s": 0.25}
    monkeypatch.setattr("verity_vllm.check.match.recorded.name_calls", name_calls)
    epoch = replayed.epoch
    rows = epoch.interior(1)[1][1]
    rows[5]["digest"] = rows[3]["digest"]      # rank 1, step 3: its value 2 hashed as its value 0
    blocks = [A.StageTwo(1, 3, 2), A.StageTwo(1, 4, 2), A.StageTwo(1, 3, 0), A.StageTwo(1, 3, 1), A.StageTwo(1, 4, 0),
              A.StageTwo(1, 4, 1), A.StageTwo(0, 3, 0)]
    assert epoch.materialize_io(blocks) == {}
    assert [epoch.found[b]["source"] for b in blocks] == [
        {"of": "step", "same": True}, {"of": "step", "same": False}, {"of": "weight"},
        {"of": None, "why": "a result of a call of no other tensor"},
        {"of": None, "why": "a value unlike its sources of the step, whose other source is outside it"},
        {"of": "step", "same": True}, {"of": "weight"}]
    more = [A.StageTwo(0, 3, 1), A.StageTwo(0, 3, 2), A.StageTwo(0, 4, 0)]
    epoch.materialize_io(more)
    assert [{k: epoch.found[b][k] for k in ("kind", "held", "why") if k in epoch.found[b]} for b in more] == [
        {"kind": "constant", "held": {"same": True}}, {"kind": "metadata", "held": {"same": False}},
        {"kind": "moved", "why": "a move across widths or dtypes, which no digest holds"}]
    assert jobs[1]["records"] == [(1300, "outs"), (1301, "outs"), (1302, "outs")]
    assert sorted(jobs[1]["values"]) == [(1300, "outs"), (1301, "outs"), (1302, "outs")]


def test_a_stage_two_blocks_values_are_those_of_the_call_that_produced_its_value_from_two_more_replays(replayed, tmp_path: Path) -> None:
    epoch = replayed.epoch
    blocks = [A.StageTwo(0, 3, 0), A.StageTwo(1, 3, 2), A.StageTwo(1, 4, 1), A.StageTwo(0, 1, 2), A.StageTwo(1, 3, 0)]
    got = epoch.materialize_io(blocks)
    assert [(w.lo, w.into and w.into.name, list(w.record), w.log, w.digest) for w in replayed.second.windows] == [
        (0, None, [], None, False), (0, A.INTERIOR, [], [], True), (0, A.LOGGED, [], [1], [1]), (0, A.KEPT, [1], [1], [1]),
        (2, None, [], None, False), (2, A.INTERIOR, [], [], True), (2, A.LOGGED, [], [3, 4], [3, 4]),
        (2, A.KEPT, [3, 4], [3, 4], [3, 4])]
    assert [(a.id, a.before_step, a.reset_before) for a in replayed.second.windows[2].arrivals] == [("b", 1, True)]
    # the last replay keeps, on each rank, the views its Calls read; a call is named by its id in the replays that log it
    assert replayed.second.windows[7].wanted == {0: {1300: {"outs": [[0, [1], [1], "uint8"]]}},
                                                 1: {1302: {"outs": [[0, [1], [1], "uint8"]]}, 1300: {"outs": [[0, [1], [1], "uint8"]]}}}
    # a step of a rank is a job, read once of the replay that logged it and once of the one that kept its views
    assert [(kind, Path(j["directory"]).relative_to(tmp_path).as_posix(), j["step"], j["units"]) for kind, j in replayed.jobs] == [
        ("name", "recorded/block-0/logged/rank0", 1, [(1102, 2)]), ("read", "recorded/block-0/kept/rank0", 1, [(1102, 2)]),
        ("name", "recorded/block-1/logged/rank0", 1, [(1300, 0)]), ("name", "recorded/block-1/logged/rank1", 1, [(1302, 2), (1300, 0)]),
        ("name", "recorded/block-1/logged/rank1", 2, [(1401, 1)]),
        ("read", "recorded/block-1/kept/rank0", 1, [(1300, 0)]), ("read", "recorded/block-1/kept/rank1", 1, [(1302, 2), (1300, 0)]),
        ("read", "recorded/block-1/kept/rank1", 2, [(1401, 1)])]
    job = replayed.jobs[3][1]
    assert job["weights"] and job["evaluate"] and job["templates"] == str(tmp_path / A.TEMPLATES)
    assert (job["fold"]["world"], job["fold"]["rank"], job["fold"]["kv_cache_dtype"]) == (8, 1, "fp8_ds_mla") and job["fold"]["target"]["card"]
    assert job["fold"]["requests"] == [     # each request with the tokens it had before the job's step
        {"request_id": "a", "prompt_token_ids": [*PROMPT_A, 7, 8, 9], "seed": None, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
         "emitted": 3},
        {"request_id": "b", "prompt_token_ids": [*PROMPT_B, 20, 21], "seed": 3, "temperature": 0.7, "top_p": 0.95, "top_k": 0,
         "emitted": 2}]
    assert set(got) == set(blocks) - {blocks[2]}      # a gap is no Call: it gets no values
    ins, outs = got[blocks[1]]
    assert sorted(ins) == ["operand1"] and sorted(outs) == ["result0"] and ins["operand1"].tolist() == [1, 1, 0]
    assert got[blocks[3]][0]["operand1"].tolist() == [0, 1, 0]
    assert epoch.found[blocks[1]] == {"block": 1, "kind": "call", "op": "aten.mm", "definition": "Gemm_v1{N=2}", "of": 2,
                                      "committed": True, "twin": {"compared": 1, "agree": True}}
    assert epoch.found[blocks[2]] == {"block": 1, "kind": "gap", "op": "a.kernel", "why": "no Definition", "committed": True}
    took = epoch.replays[1]
    assert sorted(took) == sorted([A.WARM, A.INTERIOR, A.LOGGED, A.KEPT, "name_s", "name_fold_s", "read_s", "read_fold_s",
                                   "templates", "unstable"])
    assert took["templates"]["1/4"] == {"sha256": "t2", "units": 4} and took["read_fold_s"] == [0.5] * 3
    assert took["unstable"] == {A.LOGGED: {}, A.KEPT: {}}
    # replays asked the same are read again, by an epoch without a second engine too; other steps are replayed
    assert epoch.materialize_io(blocks)[blocks[1]][0]["operand1"].tolist() == [1, 1, 0] and len(replayed.second.windows) == 8
    later = A.Epoch(tmp_path, None, A.Adapter(tmp_path, replayed.adapter.phi, tmp_path / "checkpoint", evaluate=True))
    assert set(later.materialize_io(blocks)) == set(got)
    with pytest.raises(RuntimeError, match="no second engine"):
        later.materialize_io([A.StageTwo(0, 2, 0)])


def test_a_value_the_last_replay_hashed_otherwise_than_the_interior_has_it_gets_no_values(replayed) -> None:
    replayed.second.off = 1
    block = A.StageTwo(2, 4, 0)
    assert replayed.epoch.materialize_io([block]) == {}
    assert replayed.epoch.found[block]["kind"] == "call" and not replayed.epoch.found[block]["committed"]
    assert replayed.epoch.replays[1]["unstable"] == {A.LOGGED: {}, A.KEPT: {"2/4": VALUES}}


def test_a_replay_that_numbers_a_steps_calls_otherwise_than_the_one_that_logged_them_is_refused(replayed) -> None:
    replayed.second.shift = 1
    with pytest.raises(RuntimeError, match="rank 2's calls of step 4 are 1400 up to 1403 in the replay that logged them and "
                                           "1401 up to 1404 in the one that kept their views"):
        replayed.epoch.materialize_io([A.StageTwo(2, 4, 0)])


def _job(job: dict) -> dict:
    if job["how"] == "stuck":
        threading.Event().wait()
    if job["how"] == "dies":
        os._exit(7)
    if job["how"] == "faults":
        os.kill(os.getpid(), signal.SIGSEGV)
    if job["how"] == "raises":
        raise ValueError("no such view")
    return {"units": {job["n"]: {"kind": "call"}}, "fold_s": 0.5}


def test_a_fold_past_its_seconds_or_whose_process_ends_is_stopped_and_its_step_is_unread() -> None:
    jobs = [{"how": "ok", "n": 1}, {"how": "dies"}, {"how": "ok", "n": 3}]
    one, two, three = A._bounded(_job, jobs, 2, 3600.0, context="fork")
    assert (one["units"], three["units"]) == ({1: {"kind": "call"}}, {3: {"kind": "call"}})
    assert two["unread"] == "the fold's process ended with code 7 and no result"
    # with no limit of seconds, a process that ends is still seen
    assert [got.get("unread") for got in A._bounded(_job, jobs, 2, None, context="fork")] == [None, two["unread"], None]
    (stopped,) = A._bounded(_job, [{"how": "stuck"}], 1, 0.0, context="fork")
    assert stopped["unread"] == "the fold was stopped after 0 s"
    with pytest.raises(RuntimeError, match="a fold raised:(?s:.*)ValueError: no such view"):
        A._bounded(_job, [{"how": "raises"}], 1, 3600.0, context="fork")


def test_a_fold_that_a_signal_ends_says_where_it_was(capfd: pytest.CaptureFixture) -> None:
    (got,) = A._bounded(_job, [{"how": "faults"}], 1, 3600.0, context="fork")
    assert got["unread"] == f"the fold's process ended with code {-signal.SIGSEGV} and no result"
    said = capfd.readouterr().err
    assert "Segmentation fault" in said and "in _job" in said


def test_a_recording_is_read_with_each_request_under_the_id_it_names_it_by() -> None:
    served = "cmpl-x-0-90fe0fb8"   # the engine's own id of the server's request cmpl-x-0, which a recording drops the tail of
    w = {"held": [{"id": served, "prompt": [1, 2], "tokens": [3], "sampling": {"seed": 5}}], "arrivals": [],
         "steps": {4: {"tokens": {served: [9]}}, 5: {"tokens": {served: [8]}}}}
    assert A._before(w, 5) == [{"request_id": "cmpl-x-0", "prompt_token_ids": [1, 2, 3, 9], "seed": 5, "temperature": 0.0, "top_p": 1.0,
                                "top_k": 0, "emitted": 2}]
    w["arrivals"] = [{"id": "cmpl-y-0-11", "prompt": [4], "tokens": [], "sampling": {}}]
    assert [r["emitted"] for r in A._before(w, 4)] == [1, 0]


def test_a_replay_that_is_not_the_served_block_and_a_value_the_interior_does_not_hold_are_refused(replayed) -> None:
    epoch = replayed.epoch
    with pytest.raises(LookupError, match="rank 0's step 4 produced 3 values, and value 3 is asked for"):
        epoch.materialize_io([A.StageTwo(0, 4, 3)])
    with pytest.raises(LookupError, match="no stage-one block with step 5"):
        epoch.materialize_io([A.StageTwo(0, 5, 0)])
    replayed.second.tokens = {"a": [9], "b": [21, 22, 24]}
    with pytest.raises(RuntimeError, match="boundary 1 opens is not the served one, in its tokens"):
        epoch.materialize_io([A.StageTwo(0, 4, 0)])
    assert epoch.replays[1][A.LOGGED]["differs"] == ["tokens"]


def test_a_replay_that_leaves_the_served_block_says_at_which_step_and_in_what_and_never_the_tokens() -> None:
    row = {"rows": [["a", 0, 1]], "emitted": {"a": 1}, "finished": [], "tokens": {"a": [7]}}
    w = {"lo": 10, "steps": {10: row, 11: row, 12: row}}
    assert A._first(w, {"steps": {10: row, 11: row, 12: row}}) == {}
    assert A._first(w, {"steps": {s: {"rows": row["rows"], "emitted": row["emitted"], "finished": []} for s in w["steps"]}}) == {}
    assert A._first(w, {"steps": {10: row, 11: row | {"tokens": {"a": [8]}}, 12: row | {"rows": []}}}) == {
        "first": {"step": 1, "scheduled": [1], "fields": {}, "tokens": True}}
    assert A._first(w, {"steps": {10: row, 11: row | {"emitted": {"a": 2}, "finished": ["a"]}}}) == {"first": {
        "step": 1, "scheduled": [1], "tokens": False, "fields": {"emitted": {"served": {"a": 1}, "replayed": {"a": 2}},
                                               "finished": {"served": [], "replayed": ["a"]}}}}


def core_log(d: Path, pid: int) -> None:
    """The cut's log a serving engine core of process ``pid`` keeps in the epoch ``d``, which names it."""
    (d / EP.CUT).mkdir(parents=True, exist_ok=True)
    (d / EP.CUT / f"cut.{pid}.jsonl").write_text("")


def ended() -> int:
    """The id of a process that has ended."""
    p = subprocess.Popen([sys.executable, "-c", ""])
    p.wait()
    return p.pid


def test_end_epoch_returns_once_the_advice_ends_with_its_close_and_the_description_is_compiled_through_it(
        tmp_path: Path, phi) -> None:
    served(tmp_path, upto=len(ADVICE) - 1)
    core_log(tmp_path, os.getpid())
    slept = []

    def sleep(s: float) -> None:    # serving takes the epoch's last boundary while the adapter waits
        slept.append(s)
        with (tmp_path / EP.ADVICE).open("a") as f:
            f.write(json.dumps(ADVICE[-1]) + "\n")
    adapter = A.Adapter(tmp_path, phi, tmp_path / "checkpoint", sleep=sleep)
    epoch = adapter.begin_epoch()
    with pytest.raises(RuntimeError, match="records one epoch"):
        adapter.begin_epoch()
    epoch.end_epoch()
    assert (tmp_path / EP.CLOSE).is_file() and slept == [EP.LOOK_S]
    assert [r["step"] for r in A.Epoch(tmp_path).circuit if r["kind"] == "step"] == [0, 1, 2, 3, 4]
    epoch.end_epoch()
    assert slept == [EP.LOOK_S]
    # serving that cannot reach the boundary: its engine core ended, none recorded the epoch, or close_s passed
    for name, pid, refusal in (("ended", ended(), "process [0-9]+, ended before the advice's close"),
                               ("never", None, "serving never started"), ("idle", os.getpid(), "no close after 2 s")):
        d = tmp_path / name
        d.mkdir()
        (d / EP.ADVICE).write_text(json.dumps(ADVICE[0]) + "\n")
        if pid is not None:
            core_log(d, pid)
        with pytest.raises((RuntimeError, TimeoutError), match=refusal):
            A.Epoch(d, close_s=2 * EP.LOOK_S, sleep=lambda s: None).end_epoch()


def test_release_values_stops_recording_and_replay_then_deletes_the_values_and_keeps_the_advice_and_description(
        replayed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An abort: serving ended before the advice's close, with a block replayed, and one deletion fails once."""
    epoch = replayed.epoch
    (tmp_path / EP.ADVICE).write_text("".join(json.dumps(r) + "\n" for r in ADVICE[:-1]))
    core_log(tmp_path, ended())
    described = list(epoch.circuit)
    epoch.interior(1)
    assert (tmp_path / A.RECORDED).is_dir()
    rmtree = shutil.rmtree

    def held(path, **kw) -> None:
        if Path(path).name != EP.BOUNDARIES:
            return rmtree(path, **kw)
        kw["onexc"](os.rmdir, path, PermissionError("held"))
    monkeypatch.setattr(shutil, "rmtree", held)
    with pytest.raises(OSError, match=f"tries again: {tmp_path / EP.BOUNDARIES}: held$"):
        epoch.release_values()
    assert (tmp_path / EP.CLOSE).is_file() and replayed.second.uninstalled
    assert not (tmp_path / A.RECORDED).exists() and (tmp_path / EP.BOUNDARIES).is_dir()
    monkeypatch.setattr(shutil, "rmtree", rmtree)
    epoch.release_values()
    epoch.release_values()
    assert not (tmp_path / EP.BOUNDARIES).exists()
    # the advice stays, rid of its request values, and the description is the compiler's on it
    assert not any({"prompt", "tokens", "sampling"} & set(r) for r in epoch.advice)
    assert list(epoch.circuit) == described == list(A.Epoch(tmp_path, Compiler(replayed.adapter.phi)).circuit)


def test_the_registration_is_the_compilers_digest_and_the_weights_files_with_their_ranks(tmp_path: Path, phi) -> None:
    (tmp_path / "checkpoint").mkdir()
    for name in ("model-00002.safetensors", "model-00001.safetensors", "config.json"):
        (tmp_path / "checkpoint" / name).write_bytes(b"x")
    reg = A.Adapter(tmp_path, phi, tmp_path / "checkpoint").registration_inputs
    assert len(reg.compiler) == 128 and reg == A.Adapter(tmp_path / "other", phi, tmp_path / "checkpoint").registration_inputs
    assert list(reg.values) == ["model-00001.safetensors", "model-00002.safetensors"]
    assert reg.values["model-00001.safetensors"] == (tmp_path / "checkpoint" / "model-00001.safetensors", tuple(range(8)))
    other = type(phi).from_json({**phi.to_json(), "execution": "bi-eager"})
    assert A.Adapter(tmp_path, other, tmp_path / "checkpoint").registration_inputs.compiler != reg.compiler


def test_the_registration_names_the_advices_format_and_its_length_limit_which_the_compiler_refuses_an_advice_past(
        tmp_path: Path, phi) -> None:
    served(tmp_path / "epoch", split=True)
    bits = 8 * (tmp_path / "epoch" / EP.ADVICE).stat().st_size
    (tmp_path / "checkpoint").mkdir()
    reg = A.Adapter(tmp_path / "epoch", phi, tmp_path / "checkpoint", advice_bits=bits).registration_inputs
    assert (reg.advice, reg.advice_bits) == (IDS.EPOCH_ADVICE_SCHEMA, bits)
    assert next(iter(A.Epoch(tmp_path / "epoch").advice))["advice"] == reg.advice
    whole = A.Adapter(tmp_path / "epoch", phi, tmp_path / "checkpoint", advice_bits=bits).begin_epoch()
    assert list(whole.circuit) and whole.circuit._compiler.read_bits == bits
    short = A.Adapter(tmp_path / "epoch", phi, tmp_path / "checkpoint", advice_bits=bits - 8).begin_epoch()
    with pytest.raises(ValueError, match=f"past the {bits - 8} bits its compiler is registered for"):
        list(short.circuit)
