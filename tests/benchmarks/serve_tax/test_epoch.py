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

pytest.importorskip("verity_vllm.program.predict.step_needs")

import epoch as E
from verity.commitments import row_table as RT
from verity.commitments.randomness import derive
from verity_vllm import adapter as A
from verity_vllm.engine.profiles import stand_in
from verity_vllm.pipeline import epoch_plugin as EP
from verity_vllm.engine.profiles.dense_generic import HF_CONFIG_DIR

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
    from verity_vllm.observe import digests as C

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


#: what the stand-in for the recordings' readers makes of a value, by its place among its step's
KINDS = ["call", "call", "call", "wire", "gap", "unread"]
#: where a wire's value comes from (`Recorded.source`), by the value's place among its step's: given the step's first
#: call and the value's own call and path
SOURCES = [lambda first, e, p: {"of": "step", "event": e, "path": p}] * 6


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The adapter over the record of the stand-in on one card, with a second engine, and readers of its recordings
    under which a step's values are, by place (`KINDS`): three of Calls of one operand of four words and one result of
    two (the first's Definition agrees, the second's is off, the third reads a weight the recording does not hold), one
    of a copy (whose source is its own value: `SOURCES`), one of a call no Definition states and one
    of a call the fold failed on."""
    served(tmp_path)
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: NS(**kw)))

    def units(job: dict) -> dict:
        made = {"call": {"definition": "Gemm_v1{N=2}", "of": 1}, "wire": {}, "gap": {"why": "no pattern"},
                "unread": {"why": "FoldError: view 12 has two writers"}}
        return {e: {"kind": KINDS[e % 100], "op": f"op.{KINDS[e % 100]}", **made[KINDS[e % 100]]} for e, _ in job["units"]}

    def read_calls(job: dict) -> dict:
        got = units(job)
        for e, one in got.items():
            if one["kind"] == "call":
                one |= {"inputs": {"operand0": np.arange(4, dtype=np.uint64) + e}, "outputs": {"result0": np.arange(2, dtype=np.uint64)},
                        "twin": [{"compared": 2, "agree": True}, {"compared": 2, "agree": False, "first_diff": [1]},
                                 {"compared": 0, "agree": None, "why": "LookupError: no weight source"}][e % 100]}
        return {"units": got, "fold_s": 0.5}
    (tmp_path / A.TEMPLATES).mkdir()
    with gzip.open(tmp_path / A.TEMPLATES / "t.json.gz", "wt") as f:
        json.dump({"units": [["Gemm_v1{N=2}", "site", [], 3]], "count": 3, "gaps": {"op.gap": 1}, "calls": 6, "unread": 1}, f)
    monkeypatch.setattr("verity_vllm.check.match.recorded.name_calls", lambda job: {
        "units": units(job), "wanted": {}, "template": {"sha256": "t", "units": 3}, "fold_s": 0.25,
        "values": {f"{e}:{p}": {"kind": "wire", "as": "move", "source": SOURCES[e % 100](job["records"][0][0], e, p)}
                   for e, p in job["values"]}})
    monkeypatch.setattr("verity_vllm.check.match.recorded.read_calls", read_calls)
    phi, _ = E.phi_of(STAND_IN, 1, "b300-sxm-270gb", ADVICE[0])
    second = Second()
    made = A.Adapter(tmp_path, phi, tmp_path / "checkpoint", second=lambda header: second, evaluate=True)
    made.second_engine = second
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
        assert 0 < t["sampled"] <= 5 and t["opened"] is True and sum(t["kinds"].values()) == t["sampled"]
        assert t["rematerialized"] == t["kinds"].get("call", 0) and t["commit"]["bytes"] == 48 * t["rematerialized"]
        assert sorted(t["replay"]) >= ["interior", "kept", "logged"] and t["replay"]["interior"]["differs"] == [] and "check" not in t
    assert out["passed"] == all(set(t["kinds"]) <= {"call", "wire"} for t in out["stage_two"])
    assert {w.lo for w in adapter.second_engine.windows} == {[0, 2, 4][k] for k in out["stage_one"]["sampled"]}
    shutil.rmtree(tmp_path / "recorded")   # the replays' records, which an adapter without a second engine would read
    again = E.through(A.Adapter(tmp_path, adapter.phi, tmp_path / "checkpoint"), b"\1" * 32, 2, 5, lambda o: None)
    assert again["stage_one"]["sampled"] != [] and again["stage_one_commit"]["root"] != one["root"]
    assert "no second engine" in again["stage_two"][0]["refused"] and again["passed"] is False
    epoch.release_values()
    assert not (tmp_path / EP.BOUNDARIES).exists() and not any("tokens" in r for r in epoch.advice)


def test_values_are_sampled_among_all_a_blocks_ranks_produced_each_as_its_rank_step_and_place() -> None:
    index = {"steps": [{"step": 0, "at": 0, "n": 2}, {"step": 1, "at": 2, "n": 0}, {"step": 2, "at": 2, "n": 3}]}
    interior = {r: (index, np.zeros(5, np.uint8)) for r in range(2)}
    sampled = E.sampled_values(derive(b"coin", E.STAGE_TWO, {"root": b"r"}), interior, 10, 64)
    assert {(b.rank, b.step, b.unit) for b in sampled} == {(r, s, u) for r in range(2) for s, u in ((10, 0), (10, 1), (12, 0), (12, 1), (12, 2))}
    few = E.sampled_values(derive(b"coin", E.STAGE_TWO, {"root": b"r"}), interior, 10, 3)     # a value sampled twice is one block
    assert len(sampled) == len(set(sampled)) and 0 < len(few) <= 3 and few == sampled[:len(few)]
    assert E.sampled_values(derive(b"c", E.STAGE_TWO, {"root": b"r"}), {0: ({"steps": []}, np.zeros(0))}, 0, 4) == []
    # an interior of some of a block's steps: a value's step is the one its index names
    some = {0: ({"steps": [{"step": 3, "at": 0, "n": 2}, {"step": 7, "at": 2, "n": 1}]}, np.zeros(3, np.uint8))}
    sampled = E.sampled_values(derive(b"coin", E.STAGE_TWO, {"root": b"r"}), some, 10, 64)
    assert {(b.rank, b.step, b.unit) for b in sampled} == {(0, 13, 0), (0, 13, 1), (0, 17, 0)}


def test_under_interior_steps_the_first_coin_samples_the_steps_whose_interior_is_committed(adapter) -> None:
    out = E.through(adapter, b"\1" * 32, 3, 64, lambda o: None, n_steps=1)
    epoch = out["epoch"]
    assert [t["block"] for t in out["stage_two"]] == [0, 1, 2]
    for t in out["stage_two"]:
        steps = {0: 2, 1: 2, 2: 1}[t["block"]]
        assert (t["interior"]["block_steps"], t["interior"]["steps"], t["interior"]["values"]) == (steps, 1, VALUES)
        assert t["interior"]["commit"]["rows"] == 1 and t["opened"] is True and t["sampled"] == VALUES
        (step,) = {b.step for b in epoch.found if epoch.found[b]["block"] == t["block"]}
        # the replay that hashes the interior observes that step alone, where the block has others
        interior = next(w for w in adapter.second_engine.windows if w.digest is not False and w.lo == 2 * t["block"])
        assert interior.digest == ([step] if steps > 1 else True)


def test_each_sampled_value_passes_as_a_wire_or_a_call_its_definition_gives_and_fails_the_epoch_otherwise(adapter) -> None:
    out = E.through(adapter, b"\1" * 32, 1, 64, lambda o: None, evaluate=True)
    (t,), epoch = out["stage_two"], out["epoch"]
    places = [b.unit for b in epoch.found]
    n = {kind: sum(KINDS[u] == kind for u in places) for kind in set(KINDS)}
    assert set(places) == set(range(VALUES)) and t["kinds"] == n and t["rematerialized"] == n["call"]
    assert t["gap"] == {"op.gap": n["gap"]} and t["wire"] == {"op.wire": n["wire"]} and t["call"] == {"Gemm_v1": n["call"]}
    assert t["unread"] == {"FoldError: view N has two writers": n["unread"]} and t["not_committed"] == 0 and t["not_kept"] == {}
    c = t["check"]
    assert (c["evaluated"], c["agree"], len(c["differ"])) == (places.count(0) + places.count(1), places.count(0), places.count(1))
    assert c["differ"][0]["first_diff"] == [1] and c["differ"][0]["definition"] == "Gemm_v1{N=2}"
    assert c["not_evaluated"] == {"LookupError: no weight source": places.count(2)}
    assert t["failed"] == {"gap": n["gap"], "unread": n["unread"], "a call its Definition does not give": places.count(1),
                           "a call not evaluated": places.count(2)}
    assert out["passed"] is False


def test_an_epoch_whose_sampled_values_are_wires_and_calls_that_agree_passes(adapter, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "KINDS", ["call", "wire"] * 3)
    twin = {"compared": 2, "agree": True}
    monkeypatch.setattr("verity_vllm.check.match.recorded.read_calls", lambda job: {"fold_s": 0.5, "units": {
        e: {"kind": "call", "op": "aten.mm", "definition": "Gemm_v1{N=2}", "of": 1, "inputs": {"operand0": np.arange(4, dtype=np.uint64)},
            "outputs": {"result0": np.arange(2, dtype=np.uint64)}, "twin": twin} if e % 2 == 0 else {"kind": "wire", "op": "aten.copy_"}
        for e, _ in job["units"]}})
    out = E.through(adapter, b"\1" * 32, 1, 12, lambda o: None, evaluate=True)
    (t,) = out["stage_two"]
    assert t["failed"] == {} and out["passed"] is True and t["check"]["agree"] == t["kinds"]["call"] > 0


def test_a_sampled_value_the_interior_holds_no_digest_of_fails_the_epoch(adapter, monkeypatch) -> None:
    """Two replays can't be held to agree on a value neither hashed: over the limit, or numbers the rank's own generator
    generated, which a replay can't generate again."""
    monkeypatch.setattr(sys.modules[__name__], "KINDS", ["call", "wire"] * 3)
    monkeypatch.setattr(sys.modules[__name__], "UNHASHED", {0: 1, 1: 3})
    monkeypatch.setattr("verity_vllm.check.match.recorded.read_calls", lambda job: {"fold_s": 0.5, "units": {
        e: {"kind": "call", "op": "aten.mm", "definition": "Gemm_v1{N=2}", "of": 1, "inputs": {"operand0": np.arange(4, dtype=np.uint64)},
            "outputs": {"result0": np.arange(2, dtype=np.uint64)}, "twin": {"compared": 2, "agree": True}} if e % 2 == 0 else
        {"kind": "wire", "op": "aten.copy_"} for e, _ in job["units"]}})
    out = E.through(adapter, b"\1" * 32, 1, 64, lambda o: None, evaluate=True)
    (t,), epoch = out["stage_two"], out["epoch"]
    places = [b.unit for b in epoch.found]
    assert {0, 1} <= set(places) and all(epoch.found[b]["committed"] for b in epoch.found)
    assert t["failed"] == {"a value without its digest: over the limit": places.count(0),
                           "a value without its digest: generated by the rank's own generator": places.count(1)}
    assert out["passed"] is False


def test_a_sampled_wire_passes_where_its_value_is_its_sources_and_fails_where_it_differs_or_has_none(adapter, monkeypatch) -> None:
    """A wire computes nothing: its value is held to its source's by the interior's digests where the source is a value
    of the step, and fails, named, where it is outside the step's values: no digest of the step holds a weight or bytes
    carried in."""
    monkeypatch.setattr(sys.modules[__name__], "KINDS", ["wire"] * 6)
    monkeypatch.setattr(sys.modules[__name__], "SOURCES", [
        lambda first, e, p: {"of": "step", "event": e, "path": p}, lambda first, e, p: {"of": "step", "event": first, "path": p},
        lambda first, e, p: {"of": "weight"}, lambda first, e, p: {"of": "before"},
        lambda first, e, p: {"of": None, "why": "a result of a call of 2 other tensors"},
        lambda first, e, p: {"of": "step", "event": e, "path": p}])
    out = E.through(adapter, b"\1" * 32, 1, 64, lambda o: None)
    (t,), epoch = out["stage_two"], out["epoch"]
    places = [b.unit for b in epoch.found]
    assert set(places) == set(range(VALUES)) and t["kinds"] == {"wire": len(places)}
    assert t["wires"] == {"checked": places.count(0) + places.count(5), "differ": places.count(1),
                          "outside": {"weight": places.count(2), "before": places.count(3)},
                          "unheld": {"a result of a call of N other tensors": places.count(4)}}
    assert t["failed"] == {"a wire whose value is not its source's": places.count(1), "a wire not held to a source": places.count(4),
                           "a wire whose source is outside the step: weight": places.count(2),
                           "a wire whose source is outside the step: before": places.count(3)}
    assert out["passed"] is False


def test_a_sampled_constant_or_metadata_passes_where_it_is_its_bytes_and_every_other_class_fails_by_name(adapter, monkeypatch) -> None:
    """A value a call computes nothing for passes only where something holds it: a constant or the record's integers
    by the bytes they are; a copy across widths, integers no later call reads, a value staged for no Call, and integers
    computed from request values (a gap) each fail, named."""
    monkeypatch.setattr(sys.modules[__name__], "KINDS", ["wire"] * 6)
    good = hashlib.sha512(b"").hexdigest()
    classes = [lambda d: {"kind": "constant", "as": "alloc", "digest": d}, lambda d: {"kind": "constant", "as": "alloc", "digest": good},
               lambda d: {"kind": "metadata", "as": "noop", "of": "the record", "digests": [good, d]},
               lambda d: {"kind": "metadata", "as": "noop", "of": "read by none", "why": "integer metadata no later call of the step is handed"},
               lambda d: {"kind": "moved", "as": "move", "why": "a move across widths or dtypes, which no digest holds"},
               lambda d: {"kind": "gap", "as": "metadata", "why": "an integer computed from request values"}]
    interior = {}
    real = A.Epoch.interior

    def held(self, boundary, steps=None):
        interior[boundary] = got = real(self, boundary, steps)
        return got

    def name_calls(job: dict) -> dict:
        index, rows = interior[next(iter(interior))][job["fold"]["rank"]]
        at = next(x for x in index["steps"] if x["step"] == job["step"])
        digest = {int(r["event"]) - at["first"]: r["digest"].tobytes().hex() for r in rows[at["at"]:at["at"] + at["n"]]}
        first = job["records"][0][0]
        return {"units": {e: {"kind": "wire", "op": "op.wire"} for e, _ in job["units"]}, "wanted": {}, "fold_s": 0.25,
                "template": {"sha256": "t", "units": 3},
                "values": {f"{e}:{p}": classes[e % 100](digest[e - first]) for e, p in job["values"]}}
    monkeypatch.setattr(A.Epoch, "interior", held)
    monkeypatch.setattr("verity_vllm.check.match.recorded.name_calls", name_calls)
    out = E.through(adapter, b"\1" * 32, 1, 64, lambda o: None)
    (t,), epoch = out["stage_two"], out["epoch"]
    places = [b.unit for b in epoch.found]
    assert set(places) == set(range(VALUES))
    assert t["held"] == {"constant": places.count(0), "metadata": places.count(2)}
    assert t["failed"] == {"a constant whose value is not its bytes": places.count(1),
                           "a metadata of read by none: integer metadata no later call of the step is handed": places.count(3),
                           "moved: a move across widths or dtypes, which no digest holds": places.count(4), "gap": places.count(5)}
    assert out["passed"] is False


@pytest.mark.parametrize("differ,passed", [([], True), (["differs"], False), (["differs", "unwired"], True)])
def test_the_folded_steps_wires_are_part_of_passed_once_every_folded_step_is_wired(adapter, monkeypatch, differ, passed) -> None:
    """While some folded step has no wires, the description's hold is reported and no part of ``passed``; once every folded
    step is wired, a step whose wires differ from its fold fails the epoch."""
    monkeypatch.setattr(sys.modules[__name__], "KINDS", ["call", "wire"] * 3)
    twin = {"compared": 2, "agree": True}
    monkeypatch.setattr("verity_vllm.check.match.recorded.read_calls", lambda job: {"fold_s": 0.5, "units": {
        e: {"kind": "call", "op": "aten.mm", "definition": "Gemm_v1{N=2}", "of": 1, "inputs": {"operand0": np.arange(4, dtype=np.uint64)},
            "outputs": {"result0": np.arange(2, dtype=np.uint64)}, "twin": twin} if e % 2 == 0 else {"kind": "wire", "op": "aten.copy_"}
        for e, _ in job["units"]}})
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
    assert E.held_to_fold(circuit, folded, tmp_path) == {"steps": 4, "agree": 1, "differ": [
        {"rank": 0, "step": 3, "first": "call 2: the Definition S_v1{START=0} where the fold has S_v1{START=4} (at s)",
         "fold_gaps": 0},
        {"rank": 1, "step": 4, "unwired": "a prompt's rows", "definitions": 1, "described_gaps": 1, "fold_gaps": 0},
        {"rank": 0, "step": 5, "unread": True}]}


def test_an_epochs_folded_steps_are_reported_against_its_description(adapter) -> None:
    out = E.through(adapter, b"\1" * 32, 1, 3, lambda o: None)
    (t,) = out["stage_two"]
    assert t["described"]["steps"] == len(t["replay"]["templates"]) == len(t["described"]["differ"]) > 0
    assert all(d["fold_gaps"] == 2 and d["definitions"] > 0 for d in t["described"]["differ"]) and t["described"]["agree"] == 0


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
