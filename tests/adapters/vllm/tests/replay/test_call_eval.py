"""A Call evaluated on its captured operands and held to its captured results (`replay.call_eval.evaluate_call`), on a
capture of one GEMM written here as the observer writes one: its log's run header, its snapshots and the fold's result."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.refs import Affine
from verity.circuits.types import Array, RecordType

from op_circuits.registry import cublas_bf16 as CB
from op_circuits.registry import hopper
from op_circuits.registry.prims import BF16
from verity_vllm.replay import call_eval
from verity_vllm.replay.events import SCHEMA, RunHeader, ViewDesc
from verity_vllm.replay.fold_sources import SnapshotStore
from verity_vllm.replay.log import LogWriter
from verity_vllm.replay.values import Values

K, N, EVENT = 64, 12, 20
SPEC = bind(CB.CublasSplitKGemmWord, K=K, N=N, SPLIT_K=4, DOT=hopper.HopperBF16WgmmaDot16)
X, W, Y = (ViewDesc(1, 0, (K,), (1,), "bfloat16", "cuda:0"), ViewDesc(2, 0, (N, K), (K, 1), "bfloat16", "cuda:0"),
           ViewDesc(3, 0, (N,), (1,), "bfloat16", "cuda:0"))


def capture(d: Path, tampered: bool = False) -> NS:
    """A capture of one GEMM Call under ``d`` and the fold's result of it; with ``tampered``, its operand's snapshot
    off by a bit from the operand its result was computed on."""
    g = np.random.default_rng(1)
    x, w = (((g.integers(0x3C00, 0x3F80, n) | (g.integers(0, 2, n) << 15)).astype(np.uint16)) for n in (K, N * K))
    y = np.asarray(evaluate_batch(SPEC, x.astype(np.uint64).reshape(1, -1), w.astype(np.uint64).reshape(1, -1))).reshape(-1)
    entries = []
    for event, view, values in ((-1, W, w), (EVENT, X, x ^ 1 if tampered else x), (EVENT, Y, y.astype(np.uint16))):
        data = values.tobytes()
        sha = hashlib.sha256(data).hexdigest()
        (d / "values").mkdir(parents=True, exist_ok=True)
        (d / "values" / f"{sha[:16]}.bin").write_bytes(data)
        entries.append({"event": event, "path": "arg", "view": view.to_json(), "dtype": view.dtype, "shape": list(view.shape),
                        "strides": list(view.strides), "byte_offset": 0, "nbytes": len(data), "layout": "spanned-storage-bytes",
                        "sha256": sha, "file": f"values/{sha[:16]}.bin", "step": 0})
    (d / "snapshots.json").write_text(json.dumps({"entries": entries}))
    with LogWriter(d / "log.jsonl.gz") as log:
        log.write(RunHeader(SCHEMA, "", "", {"target": {"compute_capability": [9, 0]}, "cache": {"kv_cache_dtype": "auto"}},
                            {"case": "TOY", "repo": "toy/toy"}, {"requests": []}))
    call = {"spec": SPEC.id, "_spec": SPEC, "name": "gemm", "step": 0, "event": EVENT, "node": 0,
            "operand_views": [X, W], "output_views": [Y]}
    node = NS(fn=SPEC, args=[NS(refs=Affine("p", 0, 0, K)), NS(refs=Affine("p", 1, 0, N * K))])
    return NS(instances=[call], body=NS(nodes={0: node}), params=[("x", None), ("weights", RecordType(("w", Array(N * K, BF16))))],
              requests=[], errors=[], report=NS(unsupported=0, refusals=[]))


def test_a_call_agrees_with_its_capture_and_a_tampered_operand_does_not(tmp_path: Path) -> None:
    for tampered, agree in ((False, True), (True, False)):
        d = tmp_path / str(tampered)
        res = capture(d, tampered)
        store = SnapshotStore(d)
        twin = call_eval.evaluate_call(res, store, Values(res, store, None), res.instances[0], call_eval.write_events(res))
        assert twin["agree"] is agree and twin["compared"] == N
