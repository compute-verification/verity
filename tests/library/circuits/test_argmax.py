"""`ArgmaxIndex_v1`: its reference against the Definitions it replaces, its gates against its reference, and its lowering against
the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.batch import evaluate_batch
from verity.circuits.evaluation import evaluate
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import argmax as A
from operations.sample import argmax_reference as R
from tests.library.circuits import lowering_compare as L

ROOT = Path(__file__).parents[3]
OLD = ROOT / "library/circuits/op_circuits/registry"
NEW = ROOT / "library/circuits/operations/sample/argmax.circuit-check.json"
RNG = np.random.default_rng(11)
EDGES = {"bf16": [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0x3F81, 0xBF80, 0x0001],
         "f32": [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x3F800000, 0x3F800001, 0xBF800000, 1]}


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _rows(n: int, V: int, fmt: str) -> np.ndarray:
    """Random words, two in five an edge (zeros, infinities, NaNs, ties), the first five rows edges only."""
    edges = np.array(EDGES[fmt], np.uint16 if fmt == "bf16" else np.uint32)
    w = RNG.integers(0, 1 << edges.itemsize * 8, size=(n, V), dtype=np.uint64).astype(edges.dtype)
    m = RNG.random((n, V)) < 0.4
    w[m] = RNG.choice(edges, size=int(m.sum()))
    w[:5] = RNG.choice(edges[:4], size=(5, V))
    return w


def _eq(a, b) -> bool:
    return np.array_equal(np.asarray(a).astype(np.int64) & 0xFFFFFFFF, np.asarray(b).astype(np.int64) & 0xFFFFFFFF)


@pytest.mark.parametrize("V", [1, 2, 7, 130])
def test_reference_is_the_replaced_definitions(V):
    from op_circuits.registry import b1, ref_prims, token_select_nan_first, torch_sampler

    x, y = _rows(48, V, "bf16"), _rows(48, V, "f32")
    assert _eq(evaluate_batch(bind(token_select_nan_first.TokenSelectNanFirst, V=V), x), R.argmax(x, "bf16", "selected"))
    assert _eq(evaluate_words(bind(torch_sampler.F32ArgmaxNanFirst, V=V), y), R.argmax(y, "f32", "selected"))
    if V > 1:
        assert _eq(evaluate_batch(bind(b1.TokenSelect, V=V), x), R.argmax(x, "bf16", "skipped"))
        assert _eq(evaluate_batch(bind(ref_prims.ArgmaxRef, V=V, DT="f32"), y), R.argmax(y, "f32", "skipped"))


@pytest.mark.parametrize("fmt,nan,red", [("bf16", "skipped", "tree"), ("bf16", "selected", "tree"), ("f32", "skipped", "tree"),
                                         ("f32", "selected", "tree"), ("bf16", "skipped", "scan"), ("f32", "skipped", "scan")])
def test_gates_are_the_reference(fmt, nan, red):
    for V in (2, 70):
        x = _rows(32, V, fmt)
        assert _eq(evaluate_words(bind(A.ArgmaxIndex, width=V, format=fmt, nan=nan, reduction=red), x), R.argmax(x, fmt, nan))


@pytest.mark.parametrize("old,statics", [
    ("ArgmaxStep_v2", dict(d="ArgmaxIndexElement", format="bf16")),
    ("ArgmaxLeaf_v1{G=8,FIRST=0,FINAL=0}", dict(d="ArgmaxIndexGroup", size=8, level=0, format="bf16", nan="skipped", first=False, final=False)),
    ("ArgmaxMerge_v1{G=4,IW=6,FINAL=1}", dict(d="ArgmaxIndexGroup", size=4, level=1, format="bf16", nan=None, first=False, final=True)),
    ("F32ArgmaxLeaf_v1{G=2,FIRST=1,FINAL=1}", dict(d="ArgmaxIndexGroup", size=2, level=0, format="f32", nan="skipped", first=True, final=True)),
    ("TokenSelect_v2{V=50}", dict(d="ArgmaxIndex", width=50, format="bf16", nan="skipped", reduction="tree")),
])
def test_lowering_is_the_replaced_definitions(old, statics):
    d = getattr(A, statics.pop("d"))
    got = L.lower(bind(d, **statics))
    pin = _pin("sampling_boolean", old)
    assert (got.ands, got.type) == (pin["and"], pin["type"]), old


#: each replaced Boolean Definition's pin -> the new pin of the same circuit
SAME = {
    "ArgmaxStep_v2": "ArgmaxIndexElement_v1{format='bf16'}",
    "TokenSelect_v2{V=50}": "ArgmaxIndex_v1{width=50,format='bf16',nan='skipped',reduction='tree'}",
    "TokenSelect_v2{V=200}": "ArgmaxIndex_v1{width=200,format='bf16',nan='skipped',reduction='tree'}",
    "ArgmaxLeaf_v1{G=50,FIRST=1,FINAL=1}": "ArgmaxIndexGroup_v1{size=50,level=0,format='bf16',nan='skipped',first=True,final=True}",
    "ArgmaxLeaf_v1{G=64,FIRST=1,FINAL=0}": "ArgmaxIndexGroup_v1{size=64,level=0,format='bf16',nan='skipped',first=True,final=False}",
    "ArgmaxLeaf_v1{G=64,FIRST=0,FINAL=0}": "ArgmaxIndexGroup_v1{size=64,level=0,format='bf16',nan='skipped',first=False,final=False}",
    "ArgmaxMerge_v1{G=4,IW=6,FINAL=1}": "ArgmaxIndexGroup_v1{size=4,level=1,format='bf16',nan=None,first=False,final=True}",
    "ArgmaxMerge_v1{G=2,IW=12,FINAL=1}": "ArgmaxIndexGroup_v1{size=2,level=2,format='bf16',nan=None,first=False,final=True}",
    "F32ArgmaxLeaf_v1{G=2,FIRST=1,FINAL=1}": "ArgmaxIndexGroup_v1{size=2,level=0,format='f32',nan='skipped',first=True,final=True}",
}


def test_pins_are_the_replaced_pins():
    new = json.loads(NEW.read_text())["definitions"]
    old = json.loads((OLD / "sampling_boolean.circuit-check.json").read_text())["definitions"]
    assert {o: new[n] for o, n in SAME.items()} == {o: old[o] for o in SAME}


def test_launch():
    assert A.launch("aten.argmax", 154880, "bfloat16") == dict(width=154880, format="bf16", nan="selected", reduction="tree")
    assert A.launch("greedy_sample", 151936, "bfloat16") == dict(width=151936, format="bf16", nan="skipped", reduction="scan")
    with pytest.raises(ValueError):
        A.launch("aten.argmax", 16, "float16")
    with pytest.raises(ValueError):
        bind(A.ArgmaxIndex, width=16, format="bf16", nan="selected", reduction="scan").signature()


def test_step_is_the_replaced_step():
    from op_circuits.registry import ref_prims

    got = L.lower(bind(A.ArgmaxIndexStep))
    assert (got.ands, got.type) == (_pin("boolean_sigma", "ArgmaxStepF32_v2")["and"], _pin("boolean_sigma", "ArgmaxStepF32_v2")["type"])
    rng = np.random.default_rng(7)
    carry = rng.integers(0, 1 << 32, size=(64, 3), dtype=np.uint64)
    x = rng.integers(0, 1 << 32, size=(64, 1), dtype=np.uint64)
    x[:8, 0], carry[:8, 0] = [0x7FC00000, 0, 0x80000000, 0x3F800000, 0xFF800000, 0x7F800000, 1, 0x80000001], [0, 0x80000000, 0, 0x7FC00000, 0, 0x7F800000, 0x80000001, 1]
    got = evaluate_words(bind(A.ArgmaxIndexStep), carry, x)
    want = [list(evaluate(bind(ref_prims.ArgmaxStepF32), [int(v) for v in c], int(e[0]))) for c, e in zip(carry, x)]
    assert got.tolist() == want
