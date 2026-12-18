"""An epoch taken through the protocol's steps over the adapter's interface (`epoch.through`), on an epoch's record
written by hand as the engine core's plugin writes one, with a stand-in for the second engine and for the readers of
its recordings."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("verity_vllm.compiler.step_needs")

import epoch as E
from verity.commitments import row_table as RT
from verity.commitments.randomness import derive
from verity_vllm import adapter as A
from verity_vllm.compiler.epoch_circuit import read
from verity_vllm.models import stand_in
from verity_vllm.recorder import epoch_plugin as EP
from verity_vllm.models.dense_generic import HF_CONFIG_DIR
from verity_vllm.replay.epoch_record import TEMPLATES

GREEDY = {"temperature": 0.0, "max_tokens": 5}
PROMPT = list(range(100, 140))
ADVICE = [
    {"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": {"kv_cache_dtype": "fp8_ds_mla", "speculative": None}},
    {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 40, "sampling": GREEDY, "prompt": PROMPT, "t": 0.0},
    {"kind": "boundary", "boundary": 0, "before_step": 0},
    {"kind": "step", "step": 0, "rows": [["a", 0, 40]], "emitted": {"a": 1}, "tokens": {"a": [7]}, "finished": {}, "t": 1.0},
    {"kind": "step", "step": 1, "rows": [["a", 40, 1]], "emitted": {"a": 1}, "tokens": {"a": [8]}, "finished": {}, "t": 2.0},
    {"kind": "boundary", "boundary": 1, "before_step": 2},
    {"kind": "step", "step": 2, "rows": [["a", 41, 1]], "emitted": {"a": 1}, "tokens": {"a": [9]}, "finished": {}, "t": 4.0},
    {"kind": "step", "step": 3, "rows": [["a", 42, 1]], "emitted": {"a": 1}, "tokens": {"a": [10]}, "finished": {}, "t": 5.0},
    {"kind": "boundary", "boundary": 2, "before_step": 4},
    {"kind": "step", "step": 4, "rows": [["a", 43, 1]], "emitted": {"a": 1}, "tokens": {"a": [11]},
     "finished": {"a": {"reason": "length"}}, "t": 7.0},
    {"kind": "boundary", "boundary": 3, "before_step": 5},
    {"kind": "close", "before_step": 5, "recorded_s": 0.07}]
HELD = [[{"id": "a", "n": 0, "status": "WAITING", "preemptions": 0}], [{"id": "a", "n": 2, "status": "PREEMPTED", "preemptions": 1}],
        [{"id": "a", "n": 4, "status": "PREEMPTED", "preemptions": 2}], []]
COPIED, WIDTH = [[], [1, 2], [3], [4]], 48
#: the bytes of a record of an interior (`observe.digests.DIGEST`)
E_DIGEST = 8 + 4 + 1 + 8 + 64
FULL = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text())
STAND_IN = stand_in.cut(FULL, layers=7, experts=16, heads=8)


def served(d: Path) -> None:
    """The epoch's record in ``d``: its advice, each boundary's index and one rank's K/V pages, and the cut's log."""
    d.mkdir(parents=True, exist_ok=True)
    (d / EP.ADVICE).write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in ADVICE))
    steps = [r["before_step"] for r in ADVICE if r["kind"] == "boundary"]
    for k, blocks in enumerate(COPIED):
        e = d / EP.BOUNDARIES / f"edge-{k}"
        e.mkdir(parents=True)
        (e / "rows-0.json").write_text(json.dumps({"blocks": blocks, "parts": [WIDTH]}))
        (np.arange(len(blocks) * WIDTH, dtype=np.uint8) + k).tofile(e / "rows-0.bin")
        (e / "index.json").write_text(json.dumps({
            "edge": k, "step": steps[k], "at": {"before_step": steps[k], "after_empty": 0}, "held": HELD[k],
            "preempted": [h["id"] for h in HELD[k]], "generators": {},
            "rows": {"shard": False, "index_s": 0.01, "copy_s": 0.02, "ranks": [{"rank": 0, "sample": "x"}]},
            "from": {str(k): blocks}, "pool": {"blocks": 8, "cache": k}}))
    (d / EP.CUT).mkdir()
    (d / EP.CUT / "cut.0.jsonl").write_text("".join(
        json.dumps({"edge": k, "drain_s": 0.1, "wait_s": 0.2, "cut_s": 0.3}) + "\n" for k in (1, 2)))   # not the close's


VALUES = 6
#: the values a capture lists without a digest, by their place among their step's: their kind (`observe.digests.UNHASHED`)
UNHASHED: dict[int, int] = {}


def digests(d: Path, steps: list[int], lo: int, base: int = 0) -> None:
    """A rank's digests in ``d`` as a capture writes them, of ``steps`` of a window whose first is ``lo``: `VALUES`
    values a step, value j of step s the call ``base`` + 100 s + j's (listed without a digest: `UNHASHED`)."""
    from verity_vllm.replay import digests as C

    d.mkdir(parents=True, exist_ok=True)
    rows = np.zeros(VALUES * len(steps), C.DIGEST)
    for i, s in enumerate(steps):
        for j in range(VALUES):
            kind = UNHASHED.get(j, 0)
            digest = bytes(64) if kind else hashlib.sha512(f"{s}/{j}".encode()).digest()
            rows[VALUES * i + j] = (base + 100 * s + j, 0, kind, 4, np.frombuffer(digest, np.uint8))
    rows.tofile(d / C.DIGESTS)
    (d / C.DIGEST_INDEX).write_text(json.dumps({"paths": ["outs"], "steps": [
        {"step": s - lo, "at": VALUES * i, "n": VALUES, "first": base + 100 * s, "next": base + 100 * s + VALUES,
         "signature": f"{s % 2:032x}", "unhashed": 0, "bytes": 4 * VALUES}
        for i, s in enumerate(steps)]}))


class Second:
    """`window_rerun.Rerun` as an epoch drives it: a replay that is the served block but for ``tokens``, whose
    observer writes the digests asked of it; one that logs steps has counted 1,000 calls more before each."""

    def __init__(self) -> None:
        self.windows, self.tokens = [], None

    def uninstall(self) -> None:
        pass

    def window(self, w) -> dict:
        self.windows.append(w)
        mine = [r for r in ADVICE if r["kind"] == "step" and w.lo <= r["step"] < w.hi]
        tokens: dict[str, list[int]] = {}
        for r in mine:
            for rid, ids in r["tokens"].items():
                tokens.setdefault(rid, []).extend(ids)
        if w.digest:
            digests(w.into / "rank0", [r["step"] for r in mine] if w.digest is True else list(w.digest), w.lo,
                    0 if w.digest is True else 1000)
        return {"load_s": 1.0, "wall_s": 2.0, "compare_s": 0.5, "steps": {r["step"]: {"rows": r["rows"]} for r in mine},
                "tokens": self.tokens or tokens, "closing": {"against": {"ranks": [{"rank": 0, "differing": 0}]}},
                "closing_dir": w.closing, "recorded": {"steps": list(w.record), "ranks": [{"rank": 0}]}}


#: the units each wired step's fold makes (its template, `t`), which the description's wires state
SEGMENT = [["Gemm_v1{N=2}", "site", [], 3]]
#: the step the description states no wires for (None: it wires every step), and whether it keeps its templates of no
#: Definition (else each is one of a Gemm)
UNWIRED: int | None = 4
GAPS = True
#: what the adapter evaluating a supplied Call finds, by the Call's place among its step's Calls of its Definition
TWINS = [{"compared": 2, "agree": True}, {"compared": 2, "agree": False, "first_diff": [1]},
         {"compared": 0, "agree": None, "why": "LookupError: no weight source"}]


class Wired(A.Adapter):
    """The adapter, its epoch's description compiled and then wired as `UNWIRED` and `GAPS` say: a step to `SEGMENT`."""

    def begin_epoch(self) -> A.Epoch:
        epoch = super().begin_epoch()
        out = []
        for r in epoch.record.description:
            if r["kind"] == "step" and r["step"] != UNWIRED:
                r = {k: v for k, v in r.items() if k != "unwired"} | {"wires": {"wiring": "w", "params": []}}
            elif r["kind"] == "template" and "gap" in r and not GAPS:
                r = {"kind": "template", "template": r["template"], "id": "Gemm_v1{N=2}"}
            out.append(r)
        out[1:1] = [{"kind": "segment", "segment": "s", "units": SEGMENT}, {"kind": "wiring", "wiring": "w", "items": [["s", []]]}]
        epoch.record.description.path.write_text("".join(json.dumps(r) + "\n" for r in out))
        return epoch


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The adapter over the record of the stand-in on one card, its description wired (`Wired`), with a second engine,
    and readers of its recordings under which each wired step folds to the Calls its wires state, and a Call has one
    operand of four words and one result of two, which its Definition gives as `TWINS` says."""
    served(tmp_path)
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: NS(**kw)))

    def read_calls(job: dict) -> dict:
        return {"fold_s": 0.5, "units": [
            {"inputs": {"operand0": np.arange(4, dtype=np.uint64) + place}, "outputs": {"result0": np.arange(2, dtype=np.uint64)},
             "twin": TWINS[place % 3]} for _, place, _ in job["units"]]}
    (tmp_path / TEMPLATES).mkdir()
    with gzip.open(tmp_path / TEMPLATES / "t.json.gz", "wt") as f:
        json.dump({"units": SEGMENT, "count": 3, "gaps": {"op.gap": 1}, "calls": 6, "unread": 1}, f)
    monkeypatch.setattr("verity_vllm.replay.recorded.name_calls", lambda job: {
        "units": [{} for _ in job["units"]], "wanted": {}, "template": {"sha256": "t", "units": 3}, "fold_s": 0.25})
    monkeypatch.setattr("verity_vllm.replay.recorded.read_calls", read_calls)
    phi, _ = E.phi_of(STAND_IN, 1, "b300-sxm-270gb", ADVICE[0])
    second = Second()
    made = Wired(tmp_path, phi, tmp_path / "checkpoint", second=lambda header: second, evaluate=True)
    made.second_engine, made.dir, made.phi = second, tmp_path, phi
    return made


def test_a_value_is_committed_a_row_at_a_time_and_a_row_of_it_opens() -> None:
    rows = E.Rows(np.arange(12, dtype=np.uint16).reshape(3, 2, 2))
    assert len(rows) == 3 and rows[1] == (np.arange(4, 8, dtype=np.uint16).tobytes(), 64) and list(rows)[2] == rows[2]
    assert list(E.Rows(np.arange(3, dtype=np.uint8))) == [(b"\0\1\2", 24)]
    assert list(E.Rows({"b": 1, "a": [2]})) == [(b'{"a":[2],"b":1}', 120)]
    assert list(E.Rows(np.zeros((0, 4), np.uint8))) == [(b'{"dtype":"uint8","shape":[0,4]}', 248)]
    context = bytes(64)
    values = ({"x": np.arange(8, dtype=np.uint8).reshape(2, 4), "n": 3}, {"y": np.arange(6, dtype=np.uint8).reshape(3, 2)})
    step, tables, took = E.commit(context, 5, values)
    assert took["tables"] == 3 and took["rows"] == 1 + 2 + 3 and took["bytes"] == 1 + 8 + 6
    assert [len(rows) for rows, _ in tables] == [1, 2, 3] and step.step == 5
    over = E.tree(context, [bytes(64), step.root])
    key = derive(b"coin", E.STAGE_ONE, {"root": over.root})
    assert E.opened(over, 1, step, tables, key)
    assert not E.opened(E.tree(context, [step.root, bytes(64)]), 1, step, tables, key)
    other, _, _ = E.commit(context, 5, values)
    assert other.root != step.root and RT.verify_step(step.root, context, 5, 3, 3, step.open(2, [0, 2]))
    again, _, _ = E.commit(context, 5, values, [salts for _, salts in tables])
    assert again.root == step.root


def test_an_epoch_goes_through_the_four_steps(adapter, tmp_path: Path) -> None:
    written = []
    out = E.through(adapter, b"\1" * 32, 2, 5, lambda o: written.append(json.dumps({k: v for k, v in o.items() if k != "epoch"})))
    epoch = out.pop("epoch")
    json.dumps(out)
    assert len(out["registration"]["compiler"]) == 128 and len(written) >= 4
    c = out["circuit"]
    assert c["steps"] == 5 and c["advice_records"] == len(ADVICE) and c["units"] > c["gap_units"] > 0
    assert c["bytes"] == (tmp_path / EP.CIRCUIT).stat().st_size and c["engine_s_per_step"] == 1.5
    assert sum(c["gap_units_by_call"].values()) == c["gap_units"] and 0 < c["compile_s_per_step"] * c["steps"] < c["describe_s"]
    assert c["engine_s_per_step_mean"] == 1.5
    s = out["serving"]
    assert s["closed"] and s["boundaries"] == 4 and [e["edge"] for e in s["edges"]] == [1, 2, 3]
    assert s["edges"][0]["cost_s"] == 2.0 and s["edges"][2]["cost_s"] == pytest.approx(0.03) and s["edges"][2]["cut"] is None
    assert s["edge_cost"]["cost_s"] == pytest.approx(4.03) and s["edge_cost"]["serving_s"] == 7.0
    assert s["recorder_s"] == 0.07 and s["share"] == pytest.approx(4.1 / 7.0)
    assert "sample" not in s["edges"][0]["rows"]["ranks"][0]
    one = out["stage_one_commit"]
    assert [b["block"] for b in one["blocks"]] == [0, 1, 2] and len(one["root"]) == 128
    assert one["blocks"][0]["bytes"] > 2 * WIDTH and one["bytes"] == sum(b["bytes"] for b in one["blocks"])
    assert len(out["stage_one"]["sampled"]) == 2 and out["stage_one"]["opened"] is True
    assert [t["block"] for t in out["stage_two"]] == out["stage_one"]["sampled"]
    for t in out["stage_two"]:
        steps = {0: 2, 1: 2, 2: 1}[t["block"]]
        # the block's interior is committed whole, a step a row, before its values are sampled
        assert t["interior"]["steps"] == steps and t["interior"]["values"] == VALUES * steps and len(t["interior"]["root"]) == 128
        assert t["interior"]["commit"]["rows"] == steps and t["interior"]["commit"]["bytes"] == steps * (16 + VALUES * E_DIGEST)
        assert t["interior"]["hashed_bytes"] == 4 * VALUES * steps and t["interior"]["signatures"] == min(steps, 2)
        assert 0 < t["sampled"] <= 5 and t["opened"] is True and "check" not in t
        assert t["stated"] + sum(t["failed"].values()) == t["sampled"]
        if t["stated"]:
            assert t["rematerialized"] == t["stated"] and t["commit"]["bytes"] == 48 * t["rematerialized"]
            assert sorted(t["replay"]) >= ["interior", "kept", "logged"] and t["replay"]["interior"]["differs"] == []
    differ = [d for t in out["stage_two"] if "described" in t for d in t["described"]["differ"]]
    held = not differ or any("unwired" in d for d in differ)   # which blocks the coin samples decides which steps are held
    assert out["passed"] == (held and all(not t["failed"] for t in out["stage_two"]))
    assert {w.lo for w in adapter.second_engine.windows} == {[0, 2, 4][k] for k in out["stage_one"]["sampled"]}
    shutil.rmtree(tmp_path / "recorded")   # the replays' records, which an adapter without a second engine would read
    again = E.through(A.Adapter(tmp_path, adapter.phi, tmp_path / "checkpoint"), b"\1" * 32, 2, 5, lambda o: None)
    assert again["stage_one"]["sampled"] != [] and again["stage_one_commit"]["root"] != one["root"]
    assert "no second engine" in again["stage_two"][0]["refused"] and again["passed"] is False
    epoch.release_values()
    assert not (tmp_path / EP.BOUNDARIES).exists() and not any("tokens" in r for r in epoch.advice)


def test_calls_are_sampled_among_a_blocks_described_calls_each_as_its_rank_and_unit_with_those_it_does_not_state() -> None:
    circuit = [{"kind": "template", "template": 0, "id": "A_v1"}, {"kind": "template", "template": 1, "gap": "no Definition"},
               {"kind": "step", "step": 10, "block": 3, "units": [[0, 2, 0], [1, 1, 0]], "wires": {}},
               {"kind": "step", "step": 11, "block": 3, "units": [[0, 1, 2]], "unwired": "a prompt's rows"},
               {"kind": "step", "step": 12, "block": 4, "units": [[0, 5, 3]], "wires": {}}]
    key = derive(b"coin", E.STAGE_TWO, {"root": b"r"})
    circuit = read(circuit)
    sampled = E.sampled_calls(key, circuit, 3, 2, 64)
    assert {(b.rank, b.template, b.unit): s for b, (s, _) in sampled.items()} == {
        (r, t, u): s for r in range(2) for s, t, u in ((10, 0, 0), (10, 0, 1), (10, 1, 0), (11, 0, 2))}
    # a call the description does not state is in the population, named
    assert {(b.template, b.unit): why for b, (_, why) in sampled.items()} == {
        (0, 0): None, (0, 1): None, (1, 0): "no Call: template 1 is a call no Definition states (no Definition)",
        (0, 2): "unwired: the description states no wires for step 11 (a prompt's rows)"}
    few = E.sampled_calls(key, circuit, 3, 2, 3)     # a call sampled twice is one block
    assert 0 < len(few) <= 3 and list(few) == list(sampled)[:len(few)]
    assert E.sampled_calls(key, circuit, 5, 2, 4) == {}
    # of some of the block's steps alone
    assert {s for s, _ in E.sampled_calls(key, circuit, 3, 2, 64, {11}).values()} == {11}


def test_under_interior_steps_the_first_coin_samples_the_steps_whose_interior_is_committed(adapter) -> None:
    out = E.through(adapter, b"\1" * 32, 3, 64, lambda o: None, n_steps=1)
    assert [t["block"] for t in out["stage_two"]] == [0, 1, 2]
    for t in out["stage_two"]:
        steps = {0: 2, 1: 2, 2: 1}[t["block"]]
        assert (t["interior"]["block_steps"], t["interior"]["steps"], t["interior"]["values"]) == (steps, 1, VALUES)
        assert t["interior"]["commit"]["rows"] == 1 and t["opened"] is True and t["sampled"] > 0
        # the replay that hashes the interior observes one step alone, where the block has others, and the calls
        # sampled are that step's
        windows = [w for w in adapter.second_engine.windows if w.digest is not False and w.lo == 2 * t["block"]]
        assert windows[0].digest is True if steps == 1 else len(windows[0].digest) == 1
        assert all(w.log == windows[0].digest for w in windows[1:])


def test_each_sampled_call_passes_where_it_is_stated_supplied_and_its_definition_gives_it(adapter) -> None:
    out = E.through(adapter, b"\1" * 32, 3, 64, lambda o: None, evaluate=True)
    for t in out["stage_two"]:
        failed = t["failed"]
        unstated = {why: n for why, n in failed.items() if why.startswith(("no Call", "unwired"))}
        assert t["stated"] + sum(unstated.values()) == t["sampled"] > 0
        if t["block"] == 2:     # its one step is unwired
            assert t["stated"] == 0 and "check" not in t and failed == unstated
            continue
        c = t["check"]
        assert t["rematerialized"] == t["stated"] == c["evaluated"] + sum(c["not_evaluated"].values())
        assert sum(t["by_definition"].values()) == t["rematerialized"]
        assert all(d["first_diff"] == [1] for d in c["differ"]) and set(c["not_evaluated"]) <= {"LookupError: no weight source"}
        assert failed.get("a call its Definition does not give", 0) == len(c["differ"])
        assert failed.get("a call not evaluated", 0) == sum(c["not_evaluated"].values())
    assert out["passed"] is False


def test_an_epoch_whose_sampled_calls_are_all_stated_supplied_and_given_passes(adapter, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "UNWIRED", None)
    monkeypatch.setattr(sys.modules[__name__], "GAPS", False)
    monkeypatch.setattr(sys.modules[__name__], "TWINS", [{"compared": 2, "agree": True}] * 3)
    with gzip.open(adapter.dir / TEMPLATES / "t.json.gz", "wt") as f:
        json.dump({"units": SEGMENT, "count": 3, "gaps": {}, "calls": 3, "unread": 0}, f)
    out = E.through(adapter, b"\1" * 32, 1, 12, lambda o: None, evaluate=True)
    (t,) = out["stage_two"]
    assert t["failed"] == {} and out["passed"] is True and t["check"]["agree"] == t["rematerialized"] == t["sampled"] > 0


def test_a_sampled_call_the_adapter_cannot_supply_fails_the_epoch_and_the_rest_are_committed(adapter, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "UNWIRED", None)
    monkeypatch.setattr(sys.modules[__name__], "GAPS", False)
    monkeypatch.setattr("verity_vllm.replay.recorded.name_calls", lambda job: {
        "units": [{"why": "no such Call"} if place else {} for _, place, _ in job["units"]], "wanted": {},
        "template": {"sha256": "t", "units": 3}, "fold_s": 0.25})
    out = E.through(adapter, b"\1" * 32, 1, 64, lambda o: None)
    (t,) = out["stage_two"]
    missing = t["failed"].get("unsupplied: the replay holds no such Call: no such Call", 0)
    assert t["sampled"] == t["stated"] and t["rematerialized"] == t["stated"] - missing
    assert t["commit"]["bytes"] == 48 * t["rematerialized"] and (not missing or out["passed"] is False)


@pytest.mark.parametrize("differ,passed", [([], True), (["differs"], False), (["differs", "unwired"], True)])
def test_the_folded_steps_wires_are_part_of_passed_once_every_folded_step_is_wired(adapter, monkeypatch, differ, passed) -> None:
    """While some folded step has no wires, the description's hold is reported and no part of ``passed``; once every folded
    step is wired, a step whose wires differ from its fold fails the epoch."""
    monkeypatch.setattr(sys.modules[__name__], "UNWIRED", None)
    monkeypatch.setattr(sys.modules[__name__], "GAPS", False)
    monkeypatch.setattr(sys.modules[__name__], "TWINS", [{"compared": 2, "agree": True}] * 3)
    kinds = {"differs": {"rank": 0, "step": 3, "first": "call 2: ...", "fold_gaps": 0},
             "unwired": {"rank": 0, "step": 4, "unwired": "a prompt's rows", "definitions": 0, "described_gaps": 0, "fold_gaps": 0}}
    held = {"steps": 2, "agree": 2 - len(differ), "differ": [kinds[d] for d in differ]}
    monkeypatch.setattr(E, "held_to_fold", lambda *a: held)
    out = E.through(adapter, b"\1" * 32, 1, 12, lambda o: None, evaluate=True)
    assert out["stage_two"][0]["described"] == held and out["passed"] is passed


def test_the_boundary_the_close_took_costs_its_copy_where_it_cut_a_request_too(adapter, tmp_path: Path) -> None:
    last = tmp_path / EP.BOUNDARIES / "edge-3" / "index.json"
    last.write_text(json.dumps(json.loads(last.read_text()) | {"held": [{"id": "a", "n": 5, "status": "PREEMPTED", "preemptions": 3}]}))
    found = E.S.edges_in(tmp_path / EP.BOUNDARIES, tmp_path / EP.CUT, ADVICE)
    assert found[-1]["resumed"] == 1 and found[-1]["cost_s"] is None            # no step of the epoch follows it
    s = E.through(adapter, b"\1" * 32, 2, 5, lambda o: None)["serving"]
    assert s["edges"][2]["cost_s"] == pytest.approx(0.03) and s["share"] == pytest.approx(4.1 / 7.0)


def test_a_folded_step_is_held_to_the_description_compiled_before_the_coin(tmp_path: Path) -> None:
    """A step agrees where its wires at the rank are the fold's units by digest and the fold holds no gap; a step whose
    wires differ names the first call that does, and a step without wires says why, with its Definition counts."""
    seg = [["A_v1{N=1}", "s", [], "$(p0)"], ["S_v1{START=$(4*r)}", "s", [], 2], ["A_v1{N=1}", "t", [], 3]]
    wiring = [["a segment", []]]
    circuit = [{"kind": "template", "template": 0, "id": "A_v1{N=1}"},
               {"kind": "template", "template": 1, "ids": ["S_v1{START=0}", "S_v1{START=4}"]},
               {"kind": "template", "template": 2, "gap": "no Definition", "route": "r", "what": "w"},
               {"kind": "segment", "segment": "a segment", "units": seg},
               {"kind": "wiring", "wiring": "a wiring", "items": wiring},
               {"kind": "step", "step": 3, "block": 0, "units": [[0, 5, 0], [1, 2, 0]], "wires": {"wiring": "a wiring", "params": [2]}},
               {"kind": "step", "step": 4, "block": 0, "units": [[0, 5, 5], [2, 1, 0]], "unwired": "a prompt's rows"}]
    with gzip.open(tmp_path / "x.json.gz", "wt") as f:
        json.dump({"units": [["A_v1{N=1}", "s", [], 2], ["S_v1{START=4}", "s", [], 2], ["A_v1{N=1}", "t", [], 3]],
                   "count": 7, "gaps": {}, "calls": 9, "unread": 0}, f)
    folded = {"1/3": {"sha256": "x"}, "0/3": {"sha256": "x"}, "1/4": {"sha256": "x"}, "0/5": None}
    assert E.held_to_fold(read(circuit), folded, tmp_path) == {"steps": 4, "agree": 1, "differ": [
        {"rank": 0, "step": 3, "first": "call 2: the Definition S_v1{START=0} where the fold has S_v1{START=4} (at s)",
         "fold_gaps": 0},
        {"rank": 1, "step": 4, "unwired": "a prompt's rows", "definitions": 1, "described_gaps": 1, "fold_gaps": 0},
        {"rank": 0, "step": 5, "unread": True}]}


def test_an_epochs_folded_steps_are_reported_against_its_description(adapter) -> None:
    out = E.through(adapter, b"\1" * 32, 3, 64, lambda o: None)
    for t in out["stage_two"][:2]:      # the blocks whose steps are wired
        assert t["described"]["steps"] == len(t["replay"]["templates"]) == len(t["described"]["differ"]) > 0
        assert all(d["fold_gaps"] == 2 for d in t["described"]["differ"]) and t["described"]["agree"] == 0


def test_a_replay_that_is_not_the_served_block_is_reported_and_not_committed(adapter) -> None:
    adapter.second_engine.tokens = {"a": [1, 2]}
    out = E.through(adapter, b"\1" * 32, 1, 3, lambda o: None)
    (t,) = out["stage_two"]
    assert "is not the served one, in its tokens" in t["refused"] and t["replay"]["warm"]["differs"] == ["tokens"]
    assert "commit" not in t and "interior" not in t and out["passed"] is False


def test_phi_is_class_gs_at_the_served_config_width_and_card_and_states_what_it_leaves_out() -> None:
    header = {"config": {"kv_cache_dtype": "fp8", "speculative": {"method": "mtp"}, "max_model_len": None, "other": 1}}
    phi, left = E.phi_of(FULL, 8, "b300-sxm-270gb", header)
    doc = phi.to_json()
    assert doc["target"]["card"] == "b300-sxm-270gb" and doc["tp"]["world"] == 8 and doc["engine"]["tensor_parallel_size"] == 8
    assert left == {"kv_cache_dtype": "fp8", "speculative": {"method": "mtp"}}
    one, _ = E.phi_of(STAND_IN, 1, "b300-sxm-270gb", header)
    assert one.to_json()["tp"]["world"] == 1 and one.to_json()["engine"]["tensor_parallel_size"] == 1
    assert "VERITY_DSA_TOPK" not in doc["engine"]["env"]
    for served in ("canonical", "canonical-ext"):
        env = E.phi_of(FULL, 8, "b300-sxm-270gb", header, served)[0].to_json()["engine"]["env"]
        assert env == {**doc["engine"]["env"], "VERITY_DSA_TOPK": "canonical"}
