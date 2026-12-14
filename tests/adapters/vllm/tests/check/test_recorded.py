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
from verity.circuits.refs import Affine

from verity_vllm.check.fold_compare import SnapshotStore, Values
from verity_vllm.check.match import recorded as R
from verity_vllm.definitions.registry import cublas_bf16 as CB
from verity_vllm.definitions.registry import hopper
from verity_vllm.observe.events import DispatchEnter, TritonLaunch, ViewDesc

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
        assert headers[-1].workload["sampling"] == {"greedy": greedy}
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
    assert t["units"][2][2] == [[["n", 1, 0, K, []]], [["w", 0, N * K, []]]]     # node 0's place among the step's units
    assert (t["gaps"], t["calls"], t["unread"]) == ({"vllm.moe.default": 1}, 5, 1)
    assert rec.gap_reasons(1) == {"vllm.moe.default": ["no pattern"]} and rec.gap_reasons(2) == {}
