"""The adapter's interface (`verity_vllm.adapter`) and its record of an epoch (`verity_vllm.replay.epoch_record`) on an
epoch's record written by hand as the engine core's plugin writes one: the advice of two requests over two stage-one blocks, each boundary's index, and K/V pages copied out of
`test_carried_pool`'s workers. A replay is a stand-in for `window_rerun.Rerun`, and its recordings' readers stand-ins
for `replay.recorded`'s."""
from __future__ import annotations

import gzip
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
from verity.circuits import partition_object as PO

pytest.importorskip("torch")

from tests import fake_vllm
from tests.compiler.test_joined import BOTH, REGISTERED
from tests.recorder.test_carried_pool import BLOCK_BYTES, edge_dir, rows_of, worker
from verity_vllm import adapter as A
from verity_vllm.replay import served_block as SB
from verity_vllm.replay.fold import processes as FP
from verity_vllm.recorder import step_trace as ST
from verity_vllm.recorder import carried_pool as P
from verity_vllm.recorder import epoch_plugin as EP
from verity_vllm.recorder.epoch_log import Log
from verity_vllm.replay import epoch_record as R
from verity_vllm.compiler.epoch_circuit import Compiler, compile_records, read
from verity_vllm.compiler.phi import workload_phi
from verity_vllm.base import schema_ids as IDS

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
    log = Log(tmp_path / "log.jsonl")
    assert log.more() == [] and list(log) == []
    with log.path.open("a") as f:
        f.write('{"a":1}\n{"a":2}\n{"a"')
        f.flush()
        assert log.more() == [{"a": 1}, {"a": 2}] and log.more() == []
        f.write(':3}\n')
    assert log.more() == [{"a": 3}] and list(log) == [{"a": 1}, {"a": 2}, {"a": 3}]


def test_the_circuit_is_the_compiler_on_the_advice_as_far_as_it_has_grown(tmp_path: Path, phi) -> None:
    served(tmp_path, upto=4)
    epoch = R.EpochRecord(tmp_path, Compiler(phi))
    first = epoch.description.more()
    assert first[0]["kind"] == "header" and [r["step"] for r in first if r["kind"] == "step"] == [0]
    assert epoch.description.more() == []
    served(tmp_path)
    rest = epoch.description.more()
    assert [(r["step"], r["block"]) for r in rest if r["kind"] == "step"] == [(1, 0), (2, 1), (3, 1), (4, 1)]
    assert [len(r) for r in (epoch.advice.more(), epoch.advice.more())] == [len(ADVICE), 0]
    reader = R.EpochRecord(tmp_path)
    assert list(reader.description) == first + rest and reader.description.more() == first + rest


def test_a_stage_one_blocks_values_are_read_from_storage(tmp_path: Path) -> None:
    ws = served(tmp_path)
    epoch = R.EpochRecord(tmp_path)
    got = epoch.supply([R.StageOne(0), R.StageOne(1)])
    ins, outs = got[R.StageOne(0)]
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
    ins, outs = got[R.StageOne(1)]
    assert [(r["id"], r["tokens"], r["generator"]) for r in ins["requests"]] == [("a", [7, 8], None), ("b", [20], [3, 4])]
    assert ins["kv/from"] == {"1": [1, 2]} and ins["arrivals"] == []
    assert outs["tokens"] == {"a": [9], "b": [21, 22, 23]} and outs["requests"] == []
    assert outs["kv/rank1/blocks"].tolist() == [3] and outs["kv/from"] == {"1": [1], "2": [3]}
    with pytest.raises(LookupError, match="the epoch holds no boundary 3"):
        epoch.supply([R.StageOne(2)])


def test_an_epoch_recorded_as_advice_and_values_apart_reads_and_compiles_as_one_recorded_as_one_log(tmp_path: Path, phi) -> None:
    """The advice holds no request value, and the adapter joins the values back where a block's ports need them."""
    served(tmp_path / "one")
    served(tmp_path / "two", split=True)
    one, two = R.EpochRecord(tmp_path / "one", Compiler(phi)), R.EpochRecord(tmp_path / "two", Compiler(phi))
    assert list(two._records()) == [{**r, "advice": IDS.EPOCH_ADVICE_SCHEMA} if r["kind"] == "header" else
                                   {**r, "finished": {k: {**f, "stop_reason": None} for k, f in r["finished"].items()}}
                                   if r["kind"] == "step" else r for r in ADVICE]
    assert not any({"prompt", "tokens", "sampling"} & set(r) for r in two.advice)
    assert list(two.description) == list(one.description)
    # the advice's length is the advice apart from its values, however the epoch was recorded
    assert one.description.read_bits == two.description.read_bits == 8 * two.advice.path.stat().st_size
    assert one.advice.path.stat().st_size > two.advice.path.stat().st_size
    blocks = [R.StageOne(0), R.StageOne(1)]
    got, want = two.supply(blocks), one.supply(blocks)
    for b in blocks:
        assert got[b][0] == want[b][0] and got[b][1]["tokens"] == want[b][1]["tokens"]
    two.release()
    assert not two.values.path.exists() and list(two.advice) == list(R.EpochRecord(tmp_path / "two").advice)


RANKS, VALUES, BEFORE = 8, 3, 1000


def digests(d: Path, rank: int, steps: list[int], lo: int, off: int = 0, base: int = 0) -> None:
    """A rank's digests in ``d`` as a capture writes them (`replay.capture`), of ``steps`` of a window whose first is
    ``lo``: `VALUES` values a step, value j of step s the call ``base`` + 100 s + j's, its digest of the rank, the
    step, j and ``off``."""
    from verity_vllm.replay import digests as C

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


GEMM = "Gemm_v1{N=2}"
#: the epoch's description, written by hand: on each of `RANKS` ranks, a step runs units 2s and 2s + 1 of a Gemm and
#: unit s of a call no Definition states; the description wires each step but the last
DESCRIBED = [
    {"kind": "header", "schema": IDS.EPOCH_CIRCUIT_SCHEMA, "ranks": RANKS},
    {"kind": "template", "template": 0, "id": GEMM},
    {"kind": "template", "template": 1, "gap": "no Definition", "route": "a.kernel", "what": "w"},
    {"kind": "segment", "segment": "s", "units": [[GEMM, "gemm", [], 2]]},
    {"kind": "wiring", "wiring": "w", "items": [["s", []]]},
    *({"kind": "step", "step": s, "block": int(s >= 2), "units": [[0, 2, 2 * s], [1, 1, s]], "wires": {"wiring": "w", "params": []}}
      for s in range(4)),
    {"kind": "step", "step": 4, "block": 1, "units": [[0, 2, 8], [1, 1, 4]], "unwired": "a prompt's rows"}]


@pytest.fixture
def replayed(tmp_path: Path, phi, monkeypatch: pytest.MonkeyPatch):
    """The epoch's record with its description (`DESCRIBED`), a second engine, and readers of its recordings
    (`replay.recorded`'s jobs) under which each step folds to the Calls its wires state, and a Call's operand is
    its rank, its step and its place, with two results."""
    fake_vllm.install(monkeypatch).set("vllm:SamplingParams", lambda **kw: NS(**kw))
    served(tmp_path)
    (tmp_path / EP.CIRCUIT).write_text("".join(json.dumps(r) + "\n" for r in DESCRIBED))
    (tmp_path / R.TEMPLATES).mkdir()
    with gzip.open(tmp_path / R.TEMPLATES / "t.json.gz", "wt") as f:
        json.dump({"units": [[GEMM, "gemm", [], 2]]}, f)
    jobs = []

    def name_calls(job: dict) -> dict:
        jobs.append(("name", job))
        return {"units": [{} for _ in job["units"]], "template": {"sha256": "t", "units": 2}, "fold_s": 0.25,
                "wanted": {100 * job["step"] + place: {"outs": [[0, [1], [1], "uint8"]]} for _, place, _ in job["units"]}}

    def read_calls(job: dict) -> dict:
        jobs.append(("read", job))
        return {"fold_s": 0.5, "units": [
            {"inputs": {"operand0": np.array([job["fold"]["rank"], job["step"], place], np.uint64)},
             "outputs": {"result0": np.array([1], np.uint64), "result1": np.array([2], np.uint64)},
             "twin": {"compared": 1, "agree": True}} for _, place, _ in job["units"]]}
    monkeypatch.setattr("verity_vllm.replay.recorded.name_calls", name_calls)
    monkeypatch.setattr("verity_vllm.replay.recorded.read_calls", read_calls)
    second = Second()
    epoch = R.EpochRecord(tmp_path, phi=phi, second=lambda header: second, evaluate=True)
    return NS(epoch=epoch, second=second, jobs=jobs, phi=phi, name_calls=name_calls)


def test_a_blocks_interior_is_every_value_its_steps_produced_by_digest_from_a_replay_that_keeps_none(replayed, tmp_path: Path) -> None:
    epoch = replayed.epoch
    interior = epoch.interior(1)
    warm, w = replayed.second.windows       # the block is run once, unobserved, before its first recorded replay
    assert (warm.lo, warm.hi, warm.into, warm.log, warm.digest, warm.held, warm.arrivals) == (2, 5, None, None, False, w.held, w.arrivals)
    assert (w.lo, w.hi, w.empty, list(w.record), list(w.log), w.digest, w.wanted) == (2, 5, 0, [], [], True, None)
    assert w.opening == tmp_path / EP.BOUNDARIES / "edge-1" and w.closing == tmp_path / EP.BOUNDARIES / "edge-2"
    assert w.into == tmp_path / R.RECORDED / "block-1" / R.INTERIOR and not w.arrivals
    assert {rid: (h[0], h[2]) for rid, h in w.held.items()} == {"a": (PROMPT_A, [7, 8]), "b": (PROMPT_B, [20])}
    assert (w.held["b"][1].seed, w.held["b"][1].top_p, w.held["b"][1].max_tokens) == (3, 0.95, 4)
    assert sorted(interior) == list(range(RANKS))
    index, rows = interior[5]
    assert [(x["step"], x["at"], x["n"]) for x in index["steps"]] == [(0, 0, 3), (1, 3, 3), (2, 6, 3)]
    assert rows["event"].tolist() == [200, 201, 202, 300, 301, 302, 400, 401, 402]
    assert rows[4]["digest"].tobytes() == hashlib.sha512(b"5/3/1/0").digest()
    took = epoch.replays[1][R.INTERIOR]
    assert took["differs"] == [] and took["steps"] == 3 and took["ranks"][0] == {"rank": 0}
    # an interior the epoch holds is read again, by an epoch without a second engine too
    assert epoch.interior(1) is interior and len(replayed.second.windows) == 2
    assert epoch.replays[1][R.WARM] == {"load_s": 1.0, "wall_s": 2.0, "compare_s": 0.5, "differs": []}
    later = R.EpochRecord(tmp_path, phi=replayed.phi)
    assert later.interior(1)[5][1].tobytes() == rows.tobytes()
    with pytest.raises(RuntimeError, match="no second engine"):
        later.interior(0)


def test_an_interior_of_some_of_a_blocks_steps_observes_those_alone(replayed) -> None:
    epoch = replayed.epoch
    with pytest.raises(LookupError, match="steps 4 to 5 are not all of the stage-one block boundary 1 opens, steps 2 up to 5"):
        epoch.interior(1, [5, 4])
    interior = epoch.interior(1, [4, 3, 4])
    w = replayed.second.windows[-1]
    assert (w.into.name, list(w.record), list(w.log), w.digest) == (R.INTERIOR, [], [], [3, 4])
    index, rows = interior[5]
    assert [(x["step"], x["at"], x["n"]) for x in index["steps"]] == [(1, 0, 3), (2, 3, 3)]
    assert rows[4]["digest"].tobytes() == hashlib.sha512(b"5/4/1/0").digest()
    assert epoch.interior(1) is interior and epoch.interior(1, [3, 4]) is interior and len(replayed.second.windows) == 2
    # other steps asked for are another interior, from another replay
    assert [x["step"] for x in epoch.interior(1, [2])[0][0]["steps"]] == [0] and replayed.second.windows[-1].digest == [2]


def test_a_stage_two_block_is_a_call_of_the_description_named_before_any_replay(replayed) -> None:
    """A call is one block however many results it has; the description says which stage-one block holds it, and
    names those of its calls it states none of."""
    gap = "no Call: template 1 is a call no Definition states (no Definition)"
    assert R.calls(read(DESCRIBED), 1) == [(2, 0, 4, 2, None), (2, 1, 2, 1, gap), (3, 0, 6, 2, None), (3, 1, 3, 1, gap),
                                      (4, 0, 8, 2, "unwired: the description states no wires for step 4 (a prompt's rows)"),
                                      (4, 1, 4, 1, gap)]
    where, why, stated = R._described(read(DESCRIBED), [R.StageTwo(5, 0, 7), R.StageTwo(5, 1, 3)])
    assert where == {R.StageTwo(5, 0, 7): (1, 3, GEMM, 1, 2)} and why == {R.StageTwo(5, 1, 3): gap}
    assert stated == {(5, 3): [[GEMM, "gemm", [], 2]]} and replayed.second.windows == []


def test_a_stage_two_blocks_values_are_every_port_of_its_call_from_two_more_replays(replayed, tmp_path: Path) -> None:
    epoch = replayed.epoch
    blocks = [R.StageTwo(0, 0, 7), R.StageTwo(1, 0, 6), R.StageTwo(0, 0, 1), R.StageTwo(1, 0, 7)]
    got = epoch.supply(blocks)
    assert set(got) == set(blocks)
    assert [(w.lo, w.into and w.into.name, list(w.record), w.log, w.digest) for w in replayed.second.windows] == [
        (0, None, [], None, False), (0, R.LOGGED, [], [0], [0]), (0, R.KEPT, [0], [0], [0]),
        (2, None, [], None, False), (2, R.LOGGED, [], [3], [3]), (2, R.KEPT, [3], [3], [3])]
    # a step of a rank is a job, read once of the replay that logged it and once of the one that kept the views its
    # Calls read; a Call is named by its Definition, its place among the step's Calls of it and how many those are
    assert [(kind, Path(j["directory"]).relative_to(tmp_path).as_posix(), j["step"], j["units"]) for kind, j in replayed.jobs] == [
        ("name", "recorded/block-0/logged/rank0", 0, [(GEMM, 1, 2)]), ("read", "recorded/block-0/kept/rank0", 0, [(GEMM, 1, 2)]),
        ("name", "recorded/block-1/logged/rank0", 1, [(GEMM, 1, 2)]),
        ("name", "recorded/block-1/logged/rank1", 1, [(GEMM, 0, 2), (GEMM, 1, 2)]),
        ("read", "recorded/block-1/kept/rank0", 1, [(GEMM, 1, 2)]),
        ("read", "recorded/block-1/kept/rank1", 1, [(GEMM, 0, 2), (GEMM, 1, 2)])]
    assert replayed.second.windows[5].wanted == {0: {101: {"outs": [[0, [1], [1], "uint8"]]}},
                                                 1: {100: {"outs": [[0, [1], [1], "uint8"]]}, 101: {"outs": [[0, [1], [1], "uint8"]]}}}
    job = replayed.jobs[3][1]
    assert job["weights"] and job["evaluate"] and job["templates"] == str(tmp_path / R.TEMPLATES)
    assert (job["fold"]["world"], job["fold"]["rank"], job["fold"]["kv_cache_dtype"]) == (8, 1, "fp8_ds_mla") and job["fold"]["target"]["card"]
    assert job["fold"]["requests"] == [     # each request with the tokens it had before the job's step
        {"request_id": "a", "prompt_token_ids": [*PROMPT_A, 7, 8, 9], "seed": None, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
         "emitted": 3},
        {"request_id": "b", "prompt_token_ids": [*PROMPT_B, 20, 21], "seed": 3, "temperature": 0.7, "top_p": 0.95, "top_k": 0,
         "emitted": 2}]
    # every operand and every result, in the Definition's port order
    ins, outs = got[blocks[1]]
    assert list(ins) == ["operand0"] and list(outs) == ["result0", "result1"] and ins["operand0"].tolist() == [1, 1, 0]
    assert got[blocks[2]][0]["operand0"].tolist() == [0, 0, 1]
    took = epoch.replays[1]
    assert sorted(took) == sorted([R.WARM, R.LOGGED, R.KEPT, "name_s", "name_fold_s", "read_s", "read_fold_s", "templates"])
    assert took["templates"]["1/3"] == {"sha256": "t", "units": 2} and took["read_fold_s"] == [0.5] * 2
    # repeated reads agree, by an epoch without a second engine too, from the replays asked the same
    assert epoch.supply(blocks)[blocks[1]][0]["operand0"].tolist() == [1, 1, 0] and len(replayed.second.windows) == 6
    later = R.EpochRecord(tmp_path, phi=replayed.phi, evaluate=True)
    assert {b: (v[0]["operand0"].tolist(), sorted(v[1])) for b, v in later.supply(blocks).items()} == {
        b: (v[0]["operand0"].tolist(), sorted(v[1])) for b, v in got.items()}
    # what the adapter evaluates is a diagnostic asked for apart
    assert epoch.evaluated() == dict.fromkeys(blocks, {"compared": 1, "agree": True})


def test_every_block_asked_is_supplied_or_the_call_raises_naming_each_it_cannot_and_why(replayed, monkeypatch: pytest.MonkeyPatch) -> None:
    epoch = replayed.epoch
    good, gap, unwired, beyond, rank = (R.StageTwo(0, 0, 6), R.StageTwo(0, 1, 3), R.StageTwo(0, 0, 8), R.StageTwo(0, 0, 10),
                                        R.StageTwo(8, 0, 6))
    with pytest.raises(R.Unsupplied) as e:
        epoch.supply([good, gap, unwired, beyond, rank, R.StageOne(2)])
    assert e.value.why == {
        gap: "no Call: template 1 is a call no Definition states (no Definition)",
        unwired: "unwired: the description states no wires for step 4 (a prompt's rows)",
        beyond: "the description holds no unit 10 of template 0", rank: "the description's ranks are 0 up to 8",
        R.StageOne(2): "LookupError: the epoch holds no boundary 3"}
    assert set(epoch.supply([good])) == {good}
    # a Call the replay's fold does not have, and a fold that is not the description's
    fold = replayed.name_calls
    monkeypatch.setattr("verity_vllm.replay.recorded.name_calls",
                        lambda job: fold(job) | {"units": [{"why": "the fold made 3 Calls of it"}] * len(job["units"])})
    with pytest.raises(R.Unsupplied, match="the replay holds no such Call: the fold made 3 Calls of it"):
        epoch.supply([R.StageTwo(2, 0, 6)])
    with gzip.open(epoch.dir / R.TEMPLATES / "u.json.gz", "wt") as f:
        json.dump({"units": [[GEMM, "gemm", [], 1], ["Other_v1", "gemm", [], 1]]}, f)
    monkeypatch.setattr("verity_vllm.replay.recorded.name_calls", lambda job: fold(job) | {"template": {"sha256": "u"}})
    with pytest.raises(R.Unsupplied) as e:
        epoch.supply([R.StageTwo(3, 0, 6)])
    assert e.value.why == {R.StageTwo(3, 0, 6): "the replay's fold of rank 3's step 3 is not the description's: call 1: the "
                                                "Definition Gemm_v1{N=2} where the fold has Other_v1 (at gemm)"}


def test_a_replay_that_is_not_the_served_block_or_numbers_a_steps_calls_otherwise_supplies_none_of_its_blocks(replayed) -> None:
    epoch = replayed.epoch
    replayed.second.shift = 1
    with pytest.raises(R.Unsupplied, match="rank 2's calls of step 3 are 1300 up to 1303 in the replay that logged them and "
                                           "1301 up to 1304 in the one that kept their views"):
        epoch.supply([R.StageTwo(2, 0, 6)])
    replayed.second.shift, replayed.second.tokens = 0, {"a": [9], "b": [21, 22, 24]}
    with pytest.raises(R.Unsupplied) as e:
        epoch.supply([R.StageTwo(0, 0, 4), R.StageTwo(1, 0, 5)])
    assert len(e.value.why) == 2 and all("boundary 1 opens is not the served one, in its tokens" in w for w in e.value.why.values())
    assert epoch.replays[1][R.LOGGED]["differs"] == ["tokens"]
    no_second = R.EpochRecord(epoch.dir, phi=replayed.phi)
    with pytest.raises(R.Unsupplied, match="no second engine"):
        no_second.supply([R.StageTwo(0, 0, 2)])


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
    one, two, three = FP.bounded(_job, jobs, 2, 3600.0, context="fork")
    assert (one["units"], three["units"]) == ({1: {"kind": "call"}}, {3: {"kind": "call"}})
    assert two["unread"] == "the fold's process ended with code 7 and no result"
    # with no limit of seconds, a process that ends is still seen
    assert [got.get("unread") for got in FP.bounded(_job, jobs, 2, None, context="fork")] == [None, two["unread"], None]
    (stopped,) = FP.bounded(_job, [{"how": "stuck"}], 1, 0.0, context="fork")
    assert stopped["unread"] == "the fold was stopped after 0 s"
    with pytest.raises(RuntimeError, match="a fold raised:(?s:.*)ValueError: no such view"):
        FP.bounded(_job, [{"how": "raises"}], 1, 3600.0, context="fork")


def test_a_fold_that_a_signal_ends_says_where_it_was(capfd: pytest.CaptureFixture) -> None:
    (got,) = FP.bounded(_job, [{"how": "faults"}], 1, 3600.0, context="fork")
    assert got["unread"] == f"the fold's process ended with code {-signal.SIGSEGV} and no result"
    said = capfd.readouterr().err
    assert "Segmentation fault" in said and "in _job" in said


def test_a_recording_is_read_with_each_request_under_the_id_it_names_it_by() -> None:
    served = "cmpl-x-0-90fe0fb8"   # the engine's own id of the server's request cmpl-x-0, which a recording drops the tail of
    w = {"held": [{"id": served, "prompt": [1, 2], "tokens": [3], "sampling": {"seed": 5}}], "arrivals": [],
         "steps": {4: {"tokens": {served: [9]}}, 5: {"tokens": {served: [8]}}}}
    assert SB.before(w, 5) == [{"request_id": "cmpl-x-0", "prompt_token_ids": [1, 2, 3, 9], "seed": 5, "temperature": 0.0, "top_p": 1.0,
                                "top_k": 0, "emitted": 2}]
    w["arrivals"] = [{"id": "cmpl-y-0-11", "prompt": [4], "tokens": [], "sampling": {}}]
    assert [r["emitted"] for r in SB.before(w, 4)] == [1, 0]


def test_a_replay_that_leaves_the_served_block_says_at_which_step_and_in_what_and_never_the_tokens() -> None:
    row = {"rows": [["a", 0, 1]], "emitted": {"a": 1}, "finished": [], "tokens": {"a": [7]}}
    w = {"lo": 10, "steps": {10: row, 11: row, 12: row}}
    assert SB.first(w, {"steps": {10: row, 11: row, 12: row}}) == {}
    assert SB.first(w, {"steps": {s: {"rows": row["rows"], "emitted": row["emitted"], "finished": []} for s in w["steps"]}}) == {}
    assert SB.first(w, {"steps": {10: row, 11: row | {"tokens": {"a": [8]}}, 12: row | {"rows": []}}}) == {
        "first": {"step": 1, "scheduled": [1], "fields": {}, "tokens": True}}
    assert SB.first(w, {"steps": {10: row, 11: row | {"emitted": {"a": 2}, "finished": ["a"]}}}) == {"first": {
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
    assert [r["step"] for r in R.EpochRecord(tmp_path).description if r["kind"] == "step"] == [0, 1, 2, 3, 4]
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
            A.Adapter.recorded(d, close_s=2 * EP.LOOK_S, sleep=lambda s: None).end_epoch()


def test_release_values_stops_recording_and_replay_then_deletes_the_values_and_keeps_the_advice_and_description(
        replayed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An abort: serving ended before the advice's close, with a block replayed, and one deletion fails once."""
    epoch = replayed.epoch
    (tmp_path / EP.ADVICE).write_text("".join(json.dumps(r) + "\n" for r in ADVICE[:-1]))
    core_log(tmp_path, ended())
    described = list(epoch.description)
    epoch.interior(1)
    assert (tmp_path / R.RECORDED).is_dir()
    rmtree = shutil.rmtree

    def held(path, **kw) -> None:
        if Path(path).name != EP.BOUNDARIES:
            return rmtree(path, **kw)
        kw["onexc"](os.rmdir, path, PermissionError("held"))
    monkeypatch.setattr(shutil, "rmtree", held)
    with pytest.raises(OSError, match=f"tries again: {tmp_path / EP.BOUNDARIES}: held$"):
        epoch.release()
    assert (tmp_path / EP.CLOSE).is_file() and replayed.second.uninstalled
    assert not (tmp_path / R.RECORDED).exists() and (tmp_path / EP.BOUNDARIES).is_dir()
    monkeypatch.setattr(shutil, "rmtree", rmtree)
    epoch.release()
    epoch.release()
    assert not (tmp_path / EP.BOUNDARIES).exists()
    # the advice stays, rid of its request values, and compiles to what it compiled to with them
    assert not any({"prompt", "tokens", "sampling"} & set(r) for r in epoch.advice)
    assert list(epoch.description) == described
    phi = replayed.phi
    assert list(compile_records(phi, epoch.advice)) == list(compile_records(phi, ADVICE[:-1]))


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
    assert next(iter(A.Adapter.recorded(tmp_path / "epoch").advice))["advice"] == reg.advice
    whole = A.Adapter(tmp_path / "epoch", phi, tmp_path / "checkpoint", advice_bits=bits).begin_epoch()
    assert list(whole.record.description) and whole.record.description.read_bits == bits
    short = A.Adapter(tmp_path / "epoch", phi, tmp_path / "checkpoint", advice_bits=bits - 8).begin_epoch()
    with pytest.raises(ValueError, match=f"past the {bits - 8} bits its compiler is registered for"):
        list(short.record.description)


def test_the_closed_epochs_circuit_is_cores_and_its_blocks_are_the_partitions(tmp_path: Path) -> None:
    """The circuit is the description as one circuit joined from its two ranks, whose partition Core's check accepts; a
    coarse block's values are its stage-one block's, and a block of no level of the partition is refused by name."""
    served(tmp_path, upto=len(ADVICE) - 1)
    (tmp_path / EP.CIRCUIT).write_text("".join(json.dumps(r) + "\n" for r in BOTH))
    epoch = A.Adapter.recorded(tmp_path, registered=REGISTERED)
    with pytest.raises(RuntimeError, match="not closed"):
        _ = epoch.circuit
    with (tmp_path / EP.ADVICE).open("a") as f:
        f.write(json.dumps(ADVICE[-1]) + "\n")
    got = epoch.circuit
    assert PO.verify(got.partition, got.program).ok
    assert PO.levels(got.partition) == [[(0, 8), (8, 16)], [(i, i + 1) for i in range(16)]]
    values = epoch.materialize_io([(0, 0, 8)])
    assert values[0, 0, 8][1]["tokens"] == R.EpochRecord(tmp_path).supply([R.StageOne(0)])[R.StageOne(0)][1]["tokens"]
    with pytest.raises(A.Unsupplied) as e:
        epoch.materialize_io([(1, 5, 6), (2, 0, 1)])
    assert set(e.value.why) == {(1, 5, 6), (2, 0, 1)} and "come from a replay" in e.value.why[1, 5, 6]
    assert "no block of the circuit's partition" in e.value.why[2, 0, 1]


def test_the_interface_is_the_designs_names(tmp_path: Path, phi) -> None:
    """The module gives the design's two classes and the types they take and give; an adapter its registration inputs
    and its epochs; an epoch its advice, circuit, the three calls, and the adapter's own record, which a benchmark reads."""
    assert A.__all__ == ["Adapter", "Block", "Epoch", "RegistrationInputs", "Unsupplied", "Values"]
    adapter = A.Adapter(tmp_path, phi, tmp_path / "checkpoint")
    assert sorted(n for n in {*vars(adapter), *vars(A.Adapter)} if not n.startswith("_")) == [
        "begin_epoch", "recorded", "registration_inputs"]
    epoch = adapter.begin_epoch()
    assert sorted(n for n in {*vars(epoch), *vars(A.Epoch)} if not n.startswith("_")) == [
        "advice", "circuit", "end_epoch", "materialize_io", "record", "release_values"]
