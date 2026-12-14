"""The adapter's interface (`verity_vllm.adapter`) on an epoch's record written by hand as the engine core's plugin
writes one: the advice of two requests over two stage-one blocks, each boundary's index, and K/V pages copied out of
`test_carried_pool`'s workers. A replay is a stand-in for `window_rerun.Rerun`, and its recording's reader a stand-in
for `check.match.recorded`."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("torch")

from tests import fake_vllm
from tests.pipeline.test_carried_pool import BLOCK_BYTES, edge_dir, rows_of, worker
from verity_vllm import adapter as A
from verity_vllm.pipeline import carried_pool as P
from verity_vllm.pipeline import epoch_plugin as EP
from verity_vllm.pipeline.epoch_circuit import Compiler
from verity_vllm.program.predict.step_needs import workload_phi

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


def served(d: Path, upto: int = len(ADVICE)) -> list[NS]:
    """The epoch's record in ``d``, its advice as far as record ``upto``, and the two ranks whose K/V its pages are of."""
    d.mkdir(parents=True, exist_ok=True)
    (d / EP.ADVICE).write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in ADVICE[:upto]))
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
    assert not epoch.closed and epoch.circuit.more() == []
    served(tmp_path)
    rest = epoch.circuit.more()
    assert [(r["step"], r["block"]) for r in rest if r["kind"] == "step"] == [(1, 0), (2, 1), (3, 1), (4, 1)]
    assert epoch.closed and [len(r) for r in (epoch.advice.more(), epoch.advice.more())] == [len(ADVICE), 0]
    reader = A.Epoch(tmp_path)
    assert list(reader.circuit) == first + rest and reader.circuit.more() == first + rest


def test_a_stage_one_blocks_values_are_read_from_storage(tmp_path: Path) -> None:
    ws = served(tmp_path)
    epoch = A.Epoch(tmp_path)
    got = epoch.rematerialize_io([A.StageOne(0), A.StageOne(1)])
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
        epoch.rematerialize_io([A.StageOne(2)])


class Second:
    """`window_rerun.Rerun` as an epoch drives it: each window it is handed, and a replay that is the served block but
    for ``tokens``."""

    def __init__(self, tokens: dict | None = None) -> None:
        self.windows, self.tokens = [], tokens

    def window(self, w) -> dict:
        self.windows.append(w)
        steps = {r["step"]: {"rows": r["rows"]} for r in ADVICE if r["kind"] == "step" and w.lo <= r["step"] < w.hi}
        tokens: dict[str, list[int]] = {}
        for r in ADVICE:
            if r["kind"] == "step" and w.lo <= r["step"] < w.hi:
                for rid, ids in r["tokens"].items():
                    tokens.setdefault(rid, []).extend(ids)
        return {"load_s": 1.0, "wall_s": 2.0, "compare_s": 0.5, "steps": steps, "tokens": self.tokens or tokens,
                "closing": {"against": {"ranks": [{"rank": 0, "differing": 0}, {"rank": 1, "differing": 0}]}},
                "closing_dir": w.closing, "recorded": {"steps": list(w.record), "ranks": [{"rank": 0}, {"rank": 1}]}}


@pytest.fixture
def replayed(tmp_path: Path, phi, monkeypatch: pytest.MonkeyPatch):
    """The epoch with a second engine, and a reader of its recordings in which every recorded step ran, on each rank,
    every call asked of it, a call's second operand its rank, its step and its place and its first a registered value
    the recording does not hold."""
    fake_vllm.install(monkeypatch).set("vllm:SamplingParams", lambda **kw: NS(**kw))
    served(tmp_path)
    folded = []

    def fold_recording(directory: Path, **kw):
        folded.append((directory, kw))
        rank = int(directory.name.removeprefix("rank"))
        call = lambda step, definition, place: {"step": step, "place": place}   # noqa: E731
        io = lambda c: ({1: np.array([rank, c["step"], c["place"]], np.uint64)},   # noqa: E731
                        {0: np.array([1], np.uint64), 1: np.array([2], np.uint64)})
        return NS(call=call, io=io)
    monkeypatch.setattr("verity_vllm.check.match.recorded.fold_recording", fold_recording)
    second = Second()
    adapter = A.Adapter(tmp_path, phi, tmp_path / "checkpoint", second=lambda header: second)
    return NS(epoch=adapter.open_epoch(), second=second, folded=folded, adapter=adapter)


def test_a_stage_two_blocks_values_are_recorded_in_a_replay_of_the_stage_one_block_that_holds_it(replayed, tmp_path: Path) -> None:
    epoch = replayed.epoch
    circuit = list(epoch.circuit)
    named = {r["template"] for r in circuit if r["kind"] == "template" and "id" in r}
    by_step = {r["step"]: {t: (n, at) for t, n, at in r["units"]} for r in circuit if r["kind"] == "step"}
    t = next(t for t in sorted(named) if all(t in by_step[s] for s in (1, 3, 4)) and by_step[3][t][0] >= 2)
    at3, at1 = by_step[3][t][1], by_step[1][t][1]
    blocks = [A.StageTwo(0, t, at3), A.StageTwo(1, t, at3 + 1), A.StageTwo(1, t, by_step[4][t][1]), A.StageTwo(0, t, at1)]
    where = epoch.units(blocks)
    assert [(where[b]["step"], where[b]["block"]) for b in blocks] == [(3, 1), (3, 1), (4, 1), (1, 0)]
    got = epoch.rematerialize_io(blocks)
    w0, w1 = replayed.second.windows
    assert (w1.lo, w1.hi, w1.empty, list(w1.record)) == (2, 5, 0, [3, 4]) and (w0.lo, w0.hi, list(w0.record)) == (0, 2, [1])
    assert w1.opening == tmp_path / EP.BOUNDARIES / "edge-1" and w1.closing == tmp_path / EP.BOUNDARIES / "edge-2"
    assert w1.into == tmp_path / A.RECORDED / "block-1" and not w1.arrivals
    assert {rid: (h[0], h[2]) for rid, h in w1.held.items()} == {"a": (PROMPT_A, [7, 8]), "b": (PROMPT_B, [20])}
    assert (w1.held["b"][1].seed, w1.held["b"][1].top_p, w1.held["b"][1].max_tokens) == (3, 0.95, 4)
    assert [(a.id, a.before_step, a.reset_before) for a in w0.arrivals] == [("b", 1, True)]
    ins, outs = got[blocks[1]]
    assert where[blocks[1]]["place"] == 1 and sorted(ins) == ["operand1"] and sorted(outs) == ["result0", "result1"]
    assert ins["operand1"].tolist() == [1, 0, 1] and got[blocks[2]][0]["operand1"].tolist() == [1, 1, 0]
    assert got[blocks[3]][0]["operand1"].tolist() == [0, 0, 0] and epoch.calls[blocks[2]][1] == {"step": 1, "place": 0}
    assert [d.relative_to(tmp_path).as_posix() for d, _ in replayed.folded] == [
        "recorded/block-0/rank0", "recorded/block-1/rank0", "recorded/block-1/rank1"]
    assert replayed.folded[0][1]["world"] == 8 and replayed.folded[0][1]["kv_cache_dtype"] == "fp8_ds_mla"
    assert [k["rank"] for _, k in replayed.folded] == [0, 0, 1] and replayed.folded[0][1]["target"]["card"]
    assert [k["steps"] for _, k in replayed.folded] == [[0], [0], [0, 1]]   # a rank's own units' steps, the recording's first 0
    assert replayed.folded[1][1]["requests"] == [
        {"request_id": "a", "prompt_token_ids": [*PROMPT_A, 7, 8, 9], "seed": None},
        {"request_id": "b", "prompt_token_ids": [*PROMPT_B, 20, 21], "seed": 3}]
    assert epoch.replays[1]["differs"] == [] and epoch.replays[1]["recorded"] == [3, 4]
    # a block's records are read again, by an epoch without a second engine too, and a step they do not hold is replayed
    assert epoch.rematerialize_io([blocks[2]])[blocks[2]][0]["operand1"].tolist() == [1, 1, 0] and len(replayed.second.windows) == 2
    assert replayed.folded[-1][1]["steps"] == [1]
    later = A.Epoch(tmp_path, None, A.Adapter(tmp_path, replayed.adapter.phi, tmp_path / "checkpoint"))
    assert later.rematerialize_io([blocks[0]])[blocks[0]][0]["operand1"].tolist() == [0, 0, 0] and later.replays[1]["recorded"] == [3, 4]
    with pytest.raises(RuntimeError, match="no second engine"):
        later.rematerialize_io([A.StageTwo(0, t, by_step[2][t][1])])


def test_a_recording_is_read_with_each_request_under_the_id_it_names_it_by() -> None:
    served = "cmpl-x-0-90fe0fb8"   # the engine's own id of the server's request cmpl-x-0, which a recording drops the tail of
    w = {"held": [{"id": served, "prompt": [1, 2], "tokens": [3], "sampling": {"seed": 5}}], "arrivals": [],
         "steps": {4: {"tokens": {served: [9]}}, 5: {"tokens": {served: [8]}}}}
    assert A._before(w, 5) == [{"request_id": "cmpl-x-0", "prompt_token_ids": [1, 2, 3, 9], "seed": 5}]


def test_a_replay_that_is_not_the_served_block_and_a_unit_without_a_circuit_are_refused(replayed) -> None:
    epoch = replayed.epoch
    circuit = list(epoch.circuit)
    named = {r["template"] for r in circuit if r["kind"] == "template" and "id" in r}
    template, _, unit = next(u for r in circuit if r["kind"] == "step" and r["step"] == 4 for u in r["units"] if u[0] in named)
    gap = 1 + max(r["template"] for r in circuit if r["kind"] == "template")
    with epoch.circuit.path.open("a") as f:
        f.write(json.dumps({"kind": "template", "template": gap, "what": "a kernel", "gap": "no capture"}) + "\n")
        f.write(json.dumps({"kind": "step", "step": 4, "block": 1, "units": [[gap, 1, 0]]}) + "\n")
    replayed.second.tokens = {"a": [9], "b": [21, 22, 24]}
    with pytest.raises(RuntimeError, match="boundary 1 opens is not the served one, in its tokens"):
        epoch.rematerialize_io([A.StageTwo(0, template, unit)])
    assert epoch.replays[1]["differs"] == ["tokens"]
    with pytest.raises(LookupError, match="\\(a kernel\\) has no circuit: no capture"):
        epoch.rematerialize_io([A.StageTwo(0, gap, 0)])
    with pytest.raises(LookupError, match=f"no unit 999999 of template {template}"):
        epoch.rematerialize_io([A.StageTwo(0, template, 999999)])


def test_an_epoch_is_closed_by_its_file_and_released_once_serving_has_stopped(tmp_path: Path, phi) -> None:
    served(tmp_path, upto=len(ADVICE) - 1)
    adapter = A.Adapter(tmp_path, phi, tmp_path / "checkpoint")
    epoch = adapter.open_epoch()
    with pytest.raises(RuntimeError, match="records one epoch"):
        adapter.open_epoch()
    epoch.close()
    assert (tmp_path / EP.CLOSE).is_file() and not epoch.closed
    with pytest.raises(RuntimeError, match="the epoch is open"):
        epoch.release()
    served(tmp_path)
    assert epoch.closed and len(list(epoch.circuit)) > 5
    epoch.release()
    assert not (tmp_path / EP.BOUNDARIES).exists() and not (tmp_path / EP.ADVICE).exists()
    assert (tmp_path / EP.CIRCUIT).stat().st_size > 0


def test_the_registration_is_the_compilers_digest_and_the_weights_files_with_their_ranks(tmp_path: Path, phi) -> None:
    (tmp_path / "checkpoint").mkdir()
    for name in ("model-00002.safetensors", "model-00001.safetensors", "config.json"):
        (tmp_path / "checkpoint" / name).write_bytes(b"x")
    reg = A.Adapter(tmp_path, phi, tmp_path / "checkpoint").registration
    assert len(reg.compiler) == 128 and reg == A.Adapter(tmp_path / "other", phi, tmp_path / "checkpoint").registration
    assert list(reg.values) == ["model-00001.safetensors", "model-00002.safetensors"]
    assert reg.values["model-00001.safetensors"] == (tmp_path / "checkpoint" / "model-00001.safetensors", tuple(range(8)))
    other = type(phi).from_json({**phi.to_json(), "execution": "bi-eager"})
    assert A.Adapter(tmp_path, other, tmp_path / "checkpoint").registration.compiler != reg.compiler
