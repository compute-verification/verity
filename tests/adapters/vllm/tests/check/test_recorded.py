"""A recording read back as Calls (`check.match.recorded`): a step's Calls by Definition and place, a Call's values as
its snapshots hold them, without the registered operand a recording keeps no bytes of, and its Definition held to
them. The fold's result is written by hand over a snapshot index as the observer writes one."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.refs import Affine, Concat

from verity_vllm.check.fold_compare import SnapshotStore, Values
from verity_vllm.check.match import recorded as R
from verity_vllm.definitions.registry import cublas_bf16 as CB
from verity_vllm.definitions.registry import hopper
from verity_vllm.observe.events import (
    DispatchEnter,
    DispatchExit,
    TritonLaunch,
    ViewDesc,
)

K, N = 64, 12
SPEC = bind(CB.CublasSplitKGemmWord, K=K, N=N, SPLIT_K=4, DOT=hopper.HopperBF16WgmmaDot16)
X, W, Y = (ViewDesc(1, 0, (K,), (1,), "bfloat16", "cuda:0"), ViewDesc(2, 0, (N, K), (K, 1), "bfloat16", "cuda:0"),
           ViewDesc(3, 0, (N,), (1,), "bfloat16", "cuda:0"))


def _words(g: np.random.Generator, n: int) -> np.ndarray:
    return (g.integers(0x3C00, 0x3F80, n) | (g.integers(0, 2, n) << 15)).astype(np.uint16)


def _recording(d: Path, weights: bool, wrong: bool = False, events: tuple = (), **folded) -> tuple[R.Recorded, np.ndarray, np.ndarray]:
    """A recording of two steps, the second of two Calls of one GEMM on one input: its snapshots under ``d``, with the
    GEMM's weight where ``weights``, and the second Call's result off by a bit where ``wrong``."""
    g = np.random.default_rng(1)
    x, w = _words(g, K), _words(g, N * K)
    y = np.asarray(evaluate_batch(SPEC, x.astype(np.uint64).reshape(1, -1), w.astype(np.uint64).reshape(1, -1))).reshape(-1).astype(np.uint16)
    entries = []

    def snapshot(event: int, view: ViewDesc, values: np.ndarray) -> None:
        data = values.tobytes()
        sha = hashlib.sha256(data).hexdigest()
        name = f"values/1/{sha[:16]}.bin"
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(data)
        entries.append({"event": event, "path": "arg", "view": view.to_json(), "dtype": view.dtype, "shape": list(view.shape),
                        "strides": list(view.strides), "byte_offset": 0, "nbytes": len(data),
                        "layout": "spanned-storage-bytes", "sha256": sha, "file": name, "step": 1})
    if weights:
        snapshot(-1, W, w)
    for event, bad in ((20, False), (30, wrong)):
        snapshot(event, X, x)
        snapshot(event, Y, y ^ 1 if bad else y)
    (d / "snapshots.json").write_text(json.dumps({"entries": entries}))
    call = {"spec": SPEC.id, "_spec": SPEC, "name": "gemm", "operand_views": [X, W], "output_views": [Y]}
    node = NS(fn=SPEC, args=[NS(refs=Affine("n", 0, 0, K)), NS(refs=Affine("p", 1, 0, N * K))])
    other = {**call, "_spec": NS(id="Other_v1"), "step": 1, "event": 10, "node": 0}
    instances = [{**call, "step": 1, "event": 30, "node": 3}, other, {**call, "step": 1, "event": 20, "node": 2},
                 {**call, "step": 0, "event": 5, "node": 1}, {**other, "const": {"width": 32}, "event": 11}]
    res = NS(instances=instances, body=NS(nodes={i: node for i in range(4)}), params=[("prompt", None), ("weights", None)],
             requests=[{"prompt_token_ids": []}], **folded)
    store = SnapshotStore(d)
    return R.Recorded(res, store, Values(res, store, None), frozenset({W.alloc}), events), x, y


def test_a_steps_calls_of_a_definition_are_in_the_order_the_engine_launched_them(tmp_path: Path) -> None:
    rec, _, _ = _recording(tmp_path, weights=False)
    assert rec.steps == [0, 1]
    assert [rec.call(1, SPEC.id, i)["event"] for i in (0, 1)] == [20, 30] and rec.call(1, "Other_v1", 0)["event"] == 10
    with pytest.raises(LookupError, match=r"recorded step 1 ran 2 calls of .*, and call 2 is asked for"):
        rec.call(1, SPEC.id, 2)
    with pytest.raises(LookupError, match="recorded step 2 ran 0 calls"):
        rec.call(2, SPEC.id, 0)
    # a described unit is the Call of its place where the fold made the count of them the description states
    assert R._call(rec, 1, (SPEC.id, 1, 2))["event"] == 30
    with pytest.raises(LookupError, match=f"the fold made 2 Calls of {SPEC.id} where the description states 3"):
        R._call(rec, 1, (SPEC.id, 1, 3))


def test_a_calls_values_are_its_snapshots_without_a_registered_operand_the_recording_does_not_hold(tmp_path: Path) -> None:
    rec, x, y = _recording(tmp_path / "without", weights=False)
    operands, results = rec.io(rec.call(1, SPEC.id, 0))
    assert sorted(operands) == [0] and operands[0].tolist() == x.tolist() and operands[0].dtype == np.uint64
    assert sorted(results) == [0] and results[0].tolist() == y.tolist()
    with pytest.raises(LookupError, match="no weight source"):
        rec.evaluate(rec.call(1, SPEC.id, 0))
    rec.registered = frozenset()
    with pytest.raises(LookupError, match="no weight source"):
        rec.io(rec.call(1, SPEC.id, 0))
    held, _, _ = _recording(tmp_path / "with", weights=True)
    assert sorted(held.io(held.call(1, SPEC.id, 0))[0]) == [0]      # a registered value is no value of the Call's


def test_a_recording_with_no_run_header_is_folded_under_what_its_model_attested_beside_the_log(tmp_path: Path, monkeypatch) -> None:
    import gzip

    from verity_vllm.observe.fold import fold as F
    from verity_vllm.observe.fold.profiles import generic

    headers = []

    def fold(events, profile, **kw):
        headers.append(events[0])
        raise F.FoldError("no further")
    monkeypatch.setattr(F, "fold", fold)
    monkeypatch.setattr(generic, "build_profile", lambda *a, **kw: None)
    with gzip.open(tmp_path / "log.jsonl.gz", "wt"):
        pass
    for attested in (None, {"moe_gate_ll_bf16_gemm": True}):
        if attested:
            (tmp_path / "backends.json").write_text(json.dumps(attested))
        with pytest.raises(R.Unreadable, match="no further"):
            R.fold_recording(tmp_path, role="r", hf_config={}, world=2, rank=1,
                             requests=[{"request_id": "a", "prompt_token_ids": [1], "seed": 3}])
    assert [h.profile.get("backends") for h in headers] == [None, {"moe_gate_ll_bf16_gemm": True}]
    # a request that states no temperature is not taken as greedy; a workload whose requests all state 0 is
    assert headers[1].workload == {"requests": [{"request_id": "a", "prompt_token_ids": [1], "seed": 3}], "sampling": {"greedy": False}}
    for temperature, greedy in ((0.0, True), (0.7, False)):
        with pytest.raises(R.Unreadable, match="no further"):
            R.fold_recording(tmp_path, role="r", hf_config={}, world=1, requests=[
                {"request_id": "a", "prompt_token_ids": [1], "seed": None, "temperature": 0.0, "top_p": 1.0, "top_k": 0},
                {"request_id": "b", "prompt_token_ids": [2], "seed": 5, "temperature": temperature, "top_p": 0.95, "top_k": 0}])
        assert headers[-1].workload["sampling"] == ({"greedy": True, "temperature": 0.0} if greedy else {"greedy": False})
        assert headers[-1].workload["requests"][1] == {"request_id": "b", "prompt_token_ids": [2], "seed": 5, "temperature": temperature,
                                                      "top_p": 0.95, "top_k": 0}
    assert headers[1].notes == {"tp2": {"rank": 1, "world_size": 2}} and headers[1].profile["cache"] == {"kv_cache_dtype": "auto"}


def test_a_call_is_held_to_its_definition_on_its_recorded_values(tmp_path: Path) -> None:
    rec, _, _ = _recording(tmp_path, weights=True, wrong=True)
    good, bad = rec.evaluate(rec.call(1, SPEC.id, 0)), rec.evaluate(rec.call(1, SPEC.id, 1))
    assert good["agree"] is True and good["compared"] == N
    assert bad["agree"] is False and bad["first_diff"] == [0, 1, 2, 3]


def test_what_produced_a_value_is_what_the_fold_made_of_the_engines_call_it_ran_under(tmp_path: Path) -> None:
    """The engine's calls of step 1: 20 and 30, a GEMM each (22 a call under 20's); 40, whose launch 41 no Definition
    states; 50, a copy; 60, which the fold failed on."""
    def call(i: int, parent: int | None, op: str) -> DispatchEnter:
        return DispatchEnter(i, parent, 1, "forward", op, "", [], {}, 0)

    events = (call(20, None, "aten.linear.default"), call(22, 20, "aten.addmm.default"), call(30, None, "aten.linear.default"),
              call(40, None, "vllm.moe.default"), TritonLaunch(41, 40, 1, "forward", "moe.kernel", "", {}, {}, [], None, None, 0),
              call(50, None, "aten.copy_.default"), call(60, None, "aten.topk.default"))
    rec, _, _ = _recording(tmp_path, weights=False, events=events, report=NS(refusals=[(41, "moe.kernel", "no pattern")]),
                           errors=[{"class": "FoldError", "message": "two writers", "event": 60}])
    got = rec.produced(22)
    assert (got["kind"], got["op"], [c["event"] for c in got["calls"]]) == ("call", "aten.linear.default", [20])
    assert rec.produced(41) == {"kind": "gap", "op": "vllm.moe.default", "why": "no pattern"} == rec.produced(40)
    assert rec.produced(50) == {"kind": "wire", "op": "aten.copy_.default"}
    assert rec.produced(60) == {"kind": "unread", "op": "aten.topk.default", "why": "FoldError: two writers"}
    assert rec.produced(99) == {"kind": "unread", "op": None, "why": "the log holds no such call"}
    # the step as a description states it: each Call's Definition and what its operands read, and no value
    t = rec.template(1)
    assert [u[0] for u in t["units"]] == ["Other_v1", "Other_v1", SPEC.id, SPEC.id] and t["units"][2][1] == "gemm"
    assert t["units"][2] == [SPEC.id, "gemm", [[["n", 1, 0, K, []]], [["w", 0, N * K, []]]], 1]   # the unit one before it
    assert t["count"] == 4
    assert (t["gaps"], t["calls"], t["unread"]) == ({"vllm.moe.default": 1}, 5, 1)
    assert rec.gap_reasons(1) == {"vllm.moe.default": ["no pattern"]} and rec.gap_reasons(2) == {}


def test_a_call_that_reads_what_no_device_holds_is_held_to_the_calls_that_made_it(tmp_path: Path) -> None:
    """A long row as the fold states it: under the top-k (event 20) the row's mask at its size class (six scores and two of the
    pad's) and the concentrator's settings, under the attention (event 40) the rows it selects of a table gathered off one run
    and of a zero pad, each in fold-private storage, and one Call over those rows whose result a device holds. The three are no
    values of the engine's calls; the Call's operand is their Definitions on what the recording holds, and its Definition on
    that is held to its result. A recording that kept no values names the views all four read."""
    from verity.circuits.refs import concat

    from verity_vllm.definitions.registry import dsa_topk as T
    from verity_vllm.definitions.registry import dsa_topk_mask as M
    from verity_vllm.observe.fold.resolver import Const
    from verity_vllm.program.frontend.rules.vllm_dsa import PAD_SCORE

    n, NK, TOPK, WW, slots = 6, 8, 4, 2, (7, 2, 3, 9, 0, 5)
    g = np.random.default_rng(3)
    scores = g.standard_normal(n).astype(np.float32).view(np.uint32)
    table = g.integers(0, 256, (10, WW)).astype(np.uint8)
    members = sorted(T.topk_set([int(x) for x in scores], TOPK))
    rows = table[[slots[j] for j in members]]
    SCORES, TABLE, OUT = (ViewDesc(5, 0, (1, n), (n, 1), "float32", "cuda:0"), ViewDesc(6, 0, (10, WW), (WW, 1), "uint8", "cuda:0"),
                          ViewDesc(7, 0, (1,), (1,), "uint8", "cuda:0"))
    S = M.butterfly_switches(NK, TOPK)
    MASK, SW, KEPT = (ViewDesc(-161, 0, (NK,), (1,), "bool", "cuda:0"), ViewDesc(-162, 0, (S,), (1,), "bool", "cuda:0"),
                      ViewDesc(-321, 0, (TOPK * WW,), (1,), "uint8", "cuda:0"))
    specs = [bind(M.DsaTopKMask, N=NK, TOPK=TOPK), bind(M.DsaButterflySettings, N=NK, K=TOPK),
             bind(M.DsaButterflyRowsPad, T=n, N=NK, K=TOPK, W=WW, E=8), T.Xor3x8]
    want = int(rows[0, 0] ^ rows[1, 1] ^ rows[3, 0])
    entries = []
    for event, view, values in ((20, SCORES, scores), (40, TABLE, table), (40, OUT, np.array([want], np.uint8))):
        name = f"values/{len(entries)}.bin"
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(values.tobytes())
        entries.append({"event": event, "path": "arg", "view": view.to_json(), "dtype": view.dtype, "shape": list(view.shape),
                        "strides": list(view.strides), "byte_offset": 0, "nbytes": values.nbytes, "layout": "spanned-storage-bytes",
                        "sha256": hashlib.sha256(values.tobytes()).hexdigest(), "file": name, "step": 0})
    (tmp_path / "snapshots.json").write_text(json.dumps({"entries": entries}))
    pad = Const(32, PAD_SCORE, "pad", shared=True, count=NK - n)
    zero = Const(8, 0, "pad", shared=True, count=(NK - n) * WW)
    args = [[NS(refs=Affine("p", 0, 0, NK))], [NS(refs=Affine("n", 0, 0, NK))],
            [NS(refs=Affine("n", 1, 0, S)), NS(refs=Affine("p", 0, 0, n * WW)), NS(refs=Affine("p", 0, 0, (NK - n) * WW))],
            [NS(refs=Affine("n", 2, at, 1)) for at in (0, 3, 6)]]
    assert concat([a.refs for a in args[3]]).count == 3
    views = [([None], [MASK], {"operand_pieces": {0: (SCORES, pad)}}), ([MASK], [SW], {}),
             ([SW, TABLE, None], [KEPT], {"gathered_rows": {1: slots}, "operand_pieces": {2: (zero,)}}),
             ([ViewDesc(-321, at, (1,), (1,), "uint8", "cuda:0") for at in (0, 3, 6)], [OUT], {})]
    instances = [{"spec": spec.id, "_spec": spec, "name": spec.id, "step": 0, "event": 20 if i < 2 else 40, "node": i,
                  "operand_views": ins, "output_views": outs, **more} for i, (spec, (ins, outs, more)) in enumerate(zip(specs, views))]
    res = NS(instances=instances, body=NS(nodes={i: NS(fn=spec, args=a) for i, (spec, a) in enumerate(zip(specs, args))}),
             params=[("carried_0", None), ("weights", None)], requests=[{"prompt_token_ids": []}])
    events = (DispatchEnter(20, None, 0, "forward", "verity_dsa_topk.cooperative_topk.default", "", [SCORES], {}, 0),
              DispatchEnter(40, None, 0, "forward", "py.attention.default", "", [TABLE], {}, 0))
    store = SnapshotStore(tmp_path)
    rec = R.Recorded(res, store, R.Held(res, store, frozenset({0})), frozenset(), events)
    assert [R.private(m) for m in instances] == [True, True, True, False]
    assert rec.produced(20) == {"kind": "wire", "op": "verity_dsa_topk.cooperative_topk.default"}
    got = rec.produced(40)
    assert (got["kind"], [c["_spec"].id for c in got["calls"]]) == ("call", ["Xor3x8_v1"])
    operands, results = rec.io(got["calls"][0])
    assert [int(operands[k][0]) for k in range(3)] == [int(rows[0, 0]), int(rows[1, 1]), int(rows[3, 0])]
    assert results[0].tolist() == [want]
    twin = rec.evaluate(got["calls"][0])
    assert (twin["agree"], twin["compared"]) == (True, 1)
    # the same Calls of a recording that kept its log alone: the views to keep are the scores at the top-k and, at the
    # attention, the table's gathered runs, the Call's result aside (which the engine's own call holds)
    events = (*events, DispatchExit(40, OUT))
    alone = R._Views(events)
    named = R.Recorded(res, alone, R.Held(res, alone, frozenset({0})), frozenset(), events)
    wanted = named.wanted(named.produced(40)["calls"], weights=True)
    assert wanted[20] == {"args[0]": [[0, [1, n], [n, 1], "float32"]]}
    assert sorted(v[0] for v in wanted[40]["args[0]"]) == [0, 2 * WW, 5 * WW, 7 * WW, 9 * WW] and not alone.missed


def test_a_result_a_call_keeps_to_itself_beside_one_a_device_holds_is_its_definitions(tmp_path: Path) -> None:
    """A Call with a result in fold-private storage and others on a device (a cache row's bf16 words beside the row
    the cache keeps): the recording's results of it are the device's, the Call is held to those, and what reads the
    private one reads the Definition's."""
    from verity_vllm.definitions.registry.spec import Accept

    spec = bind(Accept, K=1)
    CAND, BOTH, KEPT, COUNT, OUT = (ViewDesc(alloc, 0, (n,), (1,), "int32", "cuda:0") for alloc, n in ((30, 1), (31, 2), (-5, 1), (32, 1), (33, 2)))
    values = {CAND: [7], BOTH: [7, 9], COUNT: [1], OUT: [7, 9]}
    entries = []
    for path, v in (("args[0]", CAND), ("args[1]", BOTH), ("outs[0]", COUNT), ("outs[1]", OUT)):
        raw = np.array(values[v], np.int32).tobytes()
        name = f"values/{len(entries)}.bin"
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(raw)
        entries.append({"event": 10, "path": path, "view": v.to_json(), "dtype": v.dtype, "shape": list(v.shape),
                        "strides": list(v.strides), "byte_offset": 0, "nbytes": len(raw), "layout": "spanned-storage-bytes",
                        "sha256": hashlib.sha256(raw).hexdigest(), "file": name, "step": 0})
    (tmp_path / "snapshots.json").write_text(json.dumps({"entries": entries}))
    call = {"spec": spec.id, "_spec": spec, "name": "accept", "step": 0, "event": 10, "node": 0, "operand_views": [CAND, BOTH],
            "output_views": [KEPT, COUNT, OUT]}
    res = NS(instances=[call], body=NS(nodes={0: NS(fn=spec, args=[NS(refs=Affine("p", 0, 0, 1)), NS(refs=Affine("p", 0, 1, 2))])}),
             params=[("prompt", None), ("weights", None)], requests=[{"prompt_token_ids": []}])
    events = (DispatchEnter(10, None, 0, "sample", "a kernel", "", [CAND, BOTH], {}, 0),)
    store = SnapshotStore(tmp_path)
    held = R.Held(res, store, frozenset())
    rec = R.Recorded(res, store, held, frozenset(), events)
    assert not R.private(call) and [c["_spec"].id for c in rec.produced(10)["calls"]] == ["Accept_v1{K=1}"]
    operands, results = rec.io(call)
    assert {k: v.tolist() for k, v in operands.items()} == {0: [7], 1: [7, 9]}
    assert {k: v.tolist() for k, v in results.items()} == {1: [1], 2: [7, 9]}
    twin = rec.evaluate(call)
    assert (twin["agree"], twin["components"], twin["of_components"]) == (True, [1, 2], 3)
    # the draft's verdict, which no device holds: the Definition's on the recorded operands
    assert held.of_run("n", 0, 0, 1).tolist() == [1] and held.of_run("n", 0, 1, 2).tolist() == [1]


@pytest.mark.parametrize("in_place", [False, True])
def test_a_collectives_other_parts_are_read_of_the_other_ranks_recordings(tmp_path: Path, in_place: bool) -> None:
    """Rank 1 of three: an all-reduce of one row. Its own part is its recording's; the parts of ranks 0 and 2 are the
    tensors those ranks handed the same call, the second of the step on each, whose ids differ from this rank's, read
    from the recordings beside it: where the call writes its operand, from the last snapshot before the call, which
    the call's own snapshot no longer holds. A recording that kept its log alone names those views by rank, and a
    part that is off by a bit is a Call that does not agree."""
    from verity.circuits.refs import concat

    from verity_vllm.definitions.registry import b1_tp2
    from verity_vllm.observe.events import StepEnd, StepStart
    from verity_vllm.observe.log import LogWriter

    n, g = 8, np.random.default_rng(5)
    spec = b1_tp2.all_reduce(3, n)
    parts = [_words(g, n) for _ in range(3)]
    y = np.asarray(evaluate_batch(spec, np.concatenate(parts).astype(np.uint64).reshape(1, -1))).reshape(-1).astype(np.uint16)

    def view(alloc: int) -> ViewDesc:
        return ViewDesc(alloc, 0, (1, n), (n, 1), "bfloat16", "cuda:0")

    def recording(under: Path, rank: int, first: int, part: np.ndarray) -> tuple[list, ViewDesc, ViewDesc]:
        """Rank ``rank``'s recording: the call that makes its part, then the all-reduce, ids from ``first``."""
        d, x = under / f"rank{rank}", view(10 + rank)
        out = x if in_place else view(20 + rank)
        events = [StepStart(0, [], [], [], {}, {}, {}, 16, [], [], [], 0, 0, 0),
                  DispatchEnter(first, None, 0, "forward", "aten.linear.default", "", [], {}, 0), DispatchExit(first, x),
                  DispatchEnter(first + 10, None, 0, "forward", "vllm.all_reduce.default", "", [x], {}, 0),
                  DispatchExit(first + 10, out), StepEnd(0)]
        with LogWriter(d / "log.jsonl.gz") as log:
            for e in events:
                log.write(e)
        held = [(first, "outs", x, part), (first + 10, "outs", out, y), *([] if in_place else [(first + 10, "args[0]", x, part)])]
        entries = []
        for event, path, v, values in held:
            name = f"values/{len(entries)}.bin"
            (d / name).parent.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(values.tobytes())
            entries.append({"event": event, "path": path, "view": v.to_json(), "dtype": v.dtype, "shape": list(v.shape),
                            "strides": list(v.strides), "byte_offset": 0, "nbytes": values.nbytes,
                            "layout": "spanned-storage-bytes", "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                            "file": name, "step": 0})
        (d / "snapshots.json").write_text(json.dumps({"entries": entries}))
        return events, x, out

    def read(flip: bool, values: bool) -> R.Recorded:
        under = tmp_path / ("off" if flip else "on")
        for q in (0, 2):
            recording(under, q, 100 * (q + 1), parts[q] ^ 1 if flip and q == 2 else parts[q])
        events, x, out = recording(under, 1, 10, parts[1])
        made = bind(CB.CublasSplitKGemmWord, K=K, N=n, SPLIT_K=4, DOT=hopper.HopperBF16WgmmaDot16)
        refs = concat([Affine("p", 1, 0, n), Affine("n", 0, 0, n), Affine("p", 1, n, n)])
        instances = [{"spec": made.id, "_spec": made, "name": "linear", "step": 0, "event": 10, "node": 0, "operand_views": [],
                      "output_views": [x]},
                     {"spec": spec.id, "_spec": spec, "name": "all_reduce", "step": 0, "event": 20, "node": 1,
                      "operand_views": [x], "output_views": [out],
                      "collective": {"step": 0, "k": 0, "N": n, "peer_param": 1, "row_in_request": 0}}]
        fields = [{"param": 1, "offset": at, "peer_rank": q} for q, at in ((0, 0), (2, n))]
        res = NS(instances=instances, body=NS(nodes={0: NS(fn=made, args=[]), 1: NS(fn=spec, args=[NS(refs=refs)])}),
                 params=[("prompt", None), ("peers", None), ("weights", None)], requests=[{"prompt_token_ids": []}],
                 collectives=[{"step": 0, "k": 0, "event": 20, "own_view": x, "N": n, "fields": fields}])
        d = under / "rank1"
        store = SnapshotStore(d) if values else R._Views(events)
        return R.Recorded(res, store, R.Held(res, store, frozenset(), R.Peers(res, events, d, values)), frozenset(), events)

    rec = read(False, True)
    call = rec.call(0, spec.id, 0)
    operands, results = rec.io(call)
    assert operands[0].tolist() == np.concatenate(parts).tolist() and results[0].tolist() == y.tolist()
    assert rec.evaluate(call)["agree"] is True
    off = read(True, True)
    assert off.evaluate(off.call(0, spec.id, 0))["agree"] is False
    named = read(False, False)
    named.wanted([named.call(0, spec.id, 0)])
    at, path = (0, "outs") if in_place else (10, "args[0]")
    assert named.wanted_of_peers() == {q: {100 * (q + 1) + at: {path: [[0, [1, n], [n, 1], "bfloat16"]]}} for q in (0, 2)}
    (tmp_path / "on" / "rank2" / "log.jsonl.gz").unlink()
    with pytest.raises(LookupError, match="no recording of rank 2 beside rank1's"):
        rec.vals.peers._ranks.clear()
        rec.io(call)


def test_a_steps_template_states_a_launchs_rows_once_and_an_operand_of_many_sources_by_its_ends(tmp_path: Path) -> None:
    """Three rows of one launch, three of a second that each read the row three Calls before, and a Call that reads
    forty parts of them: the template is a unit a launch and the last Call's, whose operand is its first and last
    sixteen sources."""
    (tmp_path / "snapshots.json").write_text(json.dumps({"entries": []}))
    call = {"spec": SPEC.id, "_spec": SPEC, "operand_views": [X], "output_views": [Y], "step": 1}
    first = [{**call, "name": f"t={i}/first", "event": 10 + i, "node": i} for i in range(3)]
    second = [{**call, "name": f"t={i}/second", "event": 20 + i, "node": 3 + i} for i in range(3)]
    wide = {**call, "name": "wide", "event": 30, "node": 6}
    nodes = {i: NS(args=[NS(refs=Affine("p", 0, 0, K))]) for i in range(3)}
    nodes.update({3 + i: NS(args=[NS(refs=Affine("n", i, 0, K))]) for i in range(3)})
    nodes[6] = NS(args=[NS(refs=Concat([Affine("n", j % 6, 2 * j, 1) for j in range(40)]))])
    res = NS(instances=[wide, *second, *first], body=NS(nodes=nodes), params=[("prompt", None)], requests=[{"prompt_token_ids": []}])
    store = SnapshotStore(tmp_path)
    t = R.Recorded(res, store, Values(res, store, None)).template(1)
    assert t["count"] == 7 and [u[1:] for u in t["units"][:2]] == [
        ["t=N/first", [[["p", "prompt", K, []]]], 3], ["t=N/second", [[["n", 3, 0, K, []]]], 3]]
    (operand,) = t["units"][2][2]
    assert len(operand) == R.SOURCES + 1 and operand[R.SOURCES // 2] == ["more"]
    assert operand[0] == ["n", 6, 0, 1, []] and operand[-2:] == [["n", 6 - 38 % 6, 76, 1, []], ["n", 6 - 39 % 6, 78, 1, []]]


def test_a_reference_lists_parts_are_the_same_read_from_either_end() -> None:
    from verity.circuits.refs import Explicit, Grid, Strided

    runs = Explicit((("n", 1, 4), ("n", 1, 5), ("n", 1, 6), ("p", 0, 2), ("n", 1, 9), ("n", 1, 8)))
    assert list(R._parts(runs)) == [("n", 1, 4, 3, ()), ("p", 0, 2, 1, ()), ("n", 1, 9, 1, ()), ("n", 1, 8, 1, ())]
    refs = Concat([Affine("n", 3, 0, 4), runs, Concat([Strided("n", 2, 0, 2, 8, 1, 6), Affine("p", 0, 7, 1)]),
                   Grid(2, (("n", 5, 0, 1, ()), ("n", 6, 0, 1, ())))])
    assert list(R._parts(refs, True)) == list(R._parts(refs))[::-1]
    many = Concat([Affine("n", j, 0, 1) for j in range(R.PARTS + 5)])
    assert list(R._parts(many, True)) == list(R._parts(many))[::-1] and len(list(R._parts(many))) == 2 * (R.PARTS // 10) + 1


def test_a_read_of_a_whole_range_is_one_source_however_its_references_were_assembled() -> None:
    """Words' bytes read as strided parts that each go on where the one before ends, an Affine after them and a run of
    another node: one source of the first node and one of the second, from either end, and a part that skips leaves
    or reads one leaf twice stays its own."""
    from verity.circuits.refs import Strided

    words = Concat([*(Strided("p", 1, 48 * j, 4, 4, 1, 48) for j in range(40)), Affine("p", 1, 1920, 8), Affine("n", 2, 0, 5)])
    assert list(R._runs(words)) == [("p", 1, 0, 1928, ()), ("n", 2, 0, 5, ())]
    assert list(R._runs(words, True)) == list(R._runs(words))[::-1]
    assert R._sources(words, {2: 0}, ["prompt", "weights"], 3) == [["w", 0, 1928, []], ["n", 3, 0, 5, []]]
    gaps = Concat([Strided("p", 1, 0, 4, 8, 1, 8), Affine("p", 1, 12, 4), Strided("p", 1, 16, 1, 0, 0, 3)])
    assert list(R._runs(gaps)) == [("p", 1, 0, 8, (4, 8, 1)), ("p", 1, 12, 4, ()), ("p", 1, 16, 3, (1, 0, 0))]


def test_a_seed_and_a_runs_supplied_values_are_the_run_headers() -> None:
    params = (("prompt_0", None), ("prompt_1", None), ("seed_0", None), ("seed_1", None), ("run_1", None), ("witness", None),
              ("weights", None))
    res = NS(instances=[], params=params, requests=[{"request_id": "a", "seed": -1}, {"request_id": "b", "seed": 7}],
             supplied={"run": [{"param": 4, "fields": [{"offset": 1, "bits": "0x3f800000"}, {"offset": 0, "bits": "0x0"}]}]})
    held = R.Held(res, None)
    assert held.of_run("p", 2, 0, 1).tolist() == [(1 << 64) - 1] and held.of_run("p", 3, 0, 1).tolist() == [7]
    assert held.of_run("p", 4, 0, 2).tolist() == [0, 0x3F800000]
    with pytest.raises(LookupError, match="witness"):
        held.of_run("p", 5, 0, 1)


def test_a_float64_snapshot_reads_as_its_words(tmp_path: Path) -> None:
    view = ViewDesc(5, 0, (3,), (1,), "float64", "cuda:0")
    words = np.array([0.25, 0.5, 0.75]).view(np.uint64)
    (tmp_path / "values").mkdir()
    words.tofile(tmp_path / "values" / "u.bin")
    (tmp_path / "snapshots.json").write_text(json.dumps({"layout": "logical-row-major", "entries": [
        {"event": 9, "arg": "out0", "view": view.to_json(), "file": "values/u.bin", "step": 0}]}))
    store = SnapshotStore(tmp_path)
    assert store.extract(store.find(view, at=9), view).tolist() == words.tolist()


def test_a_wires_source_is_a_tensor_of_the_call_as_it_was_named_among_its_steps_values() -> None:
    """A wire computes nothing, so the value it produces is the bytes one of the call's tensors held before it, which
    the step's digests hold the wire's to where that tensor is a value of the step: a handed tensor's own (read) or
    another's (written), one of the two."""
    def view(alloc: int, offset: int = 0, n: int = 4) -> ViewDesc:
        return ViewDesc(alloc, offset, (n,), (1,), "float32", "cuda:0")

    a, b, w, k = view(10), view(11), view(W.alloc, 0, 8), view(50)

    def call(i: int, op: str, args: list, out: object) -> tuple:
        return DispatchEnter(i, None, 1, "forward", op, "", args, {}, 0), DispatchExit(i, out)

    events = (*call(10, "aten.mm.default", [], a), *call(11, "aten.copy_.default", [b, a], b),
              *call(12, "aten.detach_.default", [a], a), *call(13, "aten.clone.default", [w], view(13)),
              *call(14, "aten.clone.default", [k], view(14)), *call(15, "aten.eq.Tensor", [a, b], view(15)),
              *call(16, "aten.clone.default", [view(10, 0, 2)], view(16, 0, 2)),
              TritonLaunch(17, None, 1, "forward", "a.kernel", "", {"x": a}, {}, [], None, None, 0),
              *call(18, "aten.mm.default", [], view(10, 2, 2)), *call(19, "aten.clone.default", [a], view(19)),
              *call(20, "aten.new_zeros.default", [b], view(20)),
              TritonLaunch(21, None, 1, "forward", "a.copy", "", {"src": b, "dst": view(14)}, {}, [], None, None, 0))
    records = [(10, "outs"), (11, "outs"), (12, "outs"), (13, "outs"), (14, "outs"), (15, "outs"), (16, "outs"),
               (17, "args.x"), (18, "outs"), (19, "outs"), (20, "outs"), (21, "args.dst")]
    res = NS(instances=[], body=NS(nodes={}), params=[])
    rec = R.Recorded(res, None, None, frozenset({W.alloc}), events)
    assert rec.source(11, "outs", records) == {"of": "step", "event": 10, "path": "outs"}    # a copy, of its source
    assert rec.source(12, "outs", records) == {"of": "step", "event": 10, "path": "outs"}    # in place, of itself
    assert rec.source(17, "args.x", records) == {"of": "step", "event": 12, "path": "outs"}  # handed: as it was
    assert rec.source(13, "outs", records) == {"of": "weight"} and rec.source(14, "outs", records) == {"of": "before"}
    assert rec.source(15, "outs", records) == {"of": "one of", "sources": [{"of": "step", "event": 12, "path": "outs"},
                                                                         {"of": "step", "event": 11, "path": "outs"}]}
    assert rec.source(21, "args.dst", records) == {"of": "one of", "sources": [{"of": "step", "event": 14, "path": "outs"},
                                                                             {"of": "step", "event": 11, "path": "outs"}]}
    assert rec.source(16, "outs", records) == {"of": None, "why": "bytes a value of the step covers in part"}
    assert rec.source(19, "outs", records) == {"of": None, "why": "bytes a value of the step covers in part"}
    assert rec.source(20, "outs", records) == {"of": "step", "event": 11, "path": "outs"}    # held, and differs
    assert rec.source(22, "outs", records)["of"] is None
