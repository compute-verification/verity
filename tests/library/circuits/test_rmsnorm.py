"""`RmsNorm_v1`: its reference against the Definitions it replaces, its gates against its reference, and its pieces' lowerings
against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import evaluate
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops import fp32 as W
from verity.circuits.types import Array, Tuple

from operations.norm import rmsnorm as N
from operations.norm import rmsnorm_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
EPS = 1e-5
EPS_BITS = W.bits_of(np.float32(EPS))


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _words(*shape: int) -> np.ndarray:
    f = (RNG.standard_normal(shape) * RNG.choice([1e-3, 1.0, 40.0], shape)).astype(np.float32)
    return (f.view(np.uint32) >> 16).astype(np.uint16)


def _old(d, *rows, outs: int = 1) -> list[np.ndarray]:
    r = [int(v) for v in evaluate(d, *([int(v) for v in a] for a in rows))]
    n = len(r) // outs
    return [np.array(r[i * n:(i + 1) * n], np.uint16) for i in range(outs)]


@pytest.mark.parametrize("routine,n,block,residual", [
    ("cuda_scalar", 48, 48, "add"), ("cuda_vector", 48, 4, None), ("cuda_vector", 64, 2, None),
    ("cuda_vector", 48, 4, "add"), ("cuda_vector", 64, 8, "add"), ("triton_chunked", 64, 1024, None), ("triton_chunked", 2112, 1024, None),
])
def test_reference_is_the_replaced_word_definitions(routine, n, block, residual):
    from op_circuits.registry import b1
    from op_circuits.registry import cuda_rmsnorm as CR

    x, w, res = _words(n), _words(n), _words(n)
    if routine == "cuda_scalar":
        old = _old(bind(b1.RMSNormFusedCuda, N=n, EPS=EPS), x, res, w, outs=2)
    elif routine == "triton_chunked":
        old = _old(bind(b1.RMSNormTriton, N=n, EPS=EPS), x, w)
    elif residual == "add":
        old = _old(bind(CR.RMSNormFusedCudaVector8, N=n, EPS=EPS, BLOCK=block), x, res, w, outs=2)
    else:
        old = _old(bind(CR.RMSNormCudaVector8, N=n, EPS=EPS, BLOCK=block), x, w)
    got = R.rms_norm(routine, block, x, w, EPS_BITS, res if residual == "add" else None)
    got = list(got) if residual == "add" else [got]
    assert all(np.array_equal(a, b) for a, b in zip(got, old))


@pytest.mark.parametrize("n,block,warps", [(256, 256, 4), (512, 512, 4), (768, 1024, 4), (1536, 2048, 8), (384, 512, 1)])
def test_block_reference_is_the_replaced_word_definitions(n, block, warps):
    from op_circuits.registry import dsa_norm as DN

    x, w = _words(n), _words(n)
    old = (_old(bind(DN.DsaRMSNorm, N=n, EPS=EPS), x, w) if n == block and warps == 4 else
           _old(bind(DN.TritonBlockRMSNorm, N=n, BLOCK=block, WARPS=warps, EPS=EPS), x, w))
    assert np.array_equal(R.rms_norm("triton_block", block, x, w, EPS_BITS, warps=warps), old[0])


@pytest.mark.parametrize("routine,n,block,residual", [
    ("triton_block", 64, 64, None), ("triton_block", 384, 512, None),
    ("cuda_scalar", 16, 16, "add"), ("cuda_scalar", 16, 4, None), ("cuda_vector", 16, 2, None), ("cuda_vector", 16, 2, "add"),
    ("triton_chunked", 16, 1024, None),
])
def test_gates_are_the_reference(routine, n, block, residual):
    rows = 8
    x, w, res = _words(rows, n), _words(n), _words(rows, n)
    eps = np.full(rows, EPS_BITS, np.uint32)
    warps = {"triton_chunked": 4, "triton_block": 1}.get(routine)
    t = bind(N.RmsNorm, width=n, routine=routine, block=block, warps=warps, residual=residual)
    ws = np.broadcast_to(w, (rows, n))
    want = R.rms_norm(routine, block, x, w, EPS_BITS, res if residual == "add" else None, warps=warps)
    if residual == "add":
        got = np.asarray(evaluate_words(t, x, ws, eps, res)).reshape(rows, 2 * n)
        assert np.array_equal(got[:, :n], want[0]) and np.array_equal(got[:, n:], want[1])
    else:
        assert np.array_equal(np.asarray(evaluate_words(t, x, ws, eps)).reshape(rows, n), want)


#: (old pinned Definition, its module, the new Definition at the corresponding statics)
PIECES = [
    ("RMSNormSquare_v1", "boolean_norms", "RmsNormSquare_v1"),
    ("RMSNormSquareFma_v1", "boolean_norms", "RmsNormSquareAccumulate_v1"),
    ("RMSNormScaleCuda_v1", "boolean_norms", "RmsNormScaleGates_v1{routine='cuda'}"),
    ("RMSNormInvTriton_v1", "boolean_norms", "RmsNormScaleGates_v1{routine='triton'}"),
    ("RMSNormOutCuda_v1", "boolean_norms", "RmsNormElement_v1{routine='cuda'}"),
    ("RMSNormOutTriton_v1", "boolean_norms", "RmsNormElement_v1{routine='triton'}"),
    ("RMSNormThreadTriton_v1", "boolean_norms", "RmsNormEightSquares_v1"),
    ("RMSNormLaneCuda_v1{J=2}", "boolean_norms", "RmsNormLane_v1{width=2,summation='chain',residual='add'}"),
    ("RMSNormVectorLaneCuda_v1{J=2}", "boolean_norms", "RmsNormLane_v1{width=16,summation='chain',residual=None}"),
    ("RMSNormFusedVectorLaneCuda_v1{J=2}", "boolean_norms", "RmsNormLane_v1{width=16,summation='pairs',residual='add'}"),
    ("RMSNormLanesCuda_v1{N=16,BLOCK=1024}", "boolean_norms", "RmsNormLanes_v1{width=16,routine='cuda_scalar',block=1024,warps=None,residual='add'}"),
    ("RMSNormVectorLanesCuda_v1{N=24,BLOCK=2,FUSED=False}", "boolean_norms",
     "RmsNormLanes_v1{width=24,routine='cuda_vector',block=2,warps=None,residual=None}"),
    ("RMSNormVectorLanesCuda_v1{N=24,BLOCK=2,FUSED=True}", "boolean_norms",
     "RmsNormLanes_v1{width=24,routine='cuda_vector',block=2,warps=None,residual='add'}"),
    ("RMSNormThreadsTriton_v1{N=16}", "boolean_norms", "RmsNormLanes_v1{width=16,routine='triton_chunked',block=1024,warps=4,residual=None}"),
    ("RMSNormWarpCuda_v1{L=16}", "boolean_norms", "RmsNormWarp_v1{lanes=16,shuffle='down'}"),
    ("RMSNormWarpsTriton_v1{N=16}", "boolean_norms", "RmsNormWarps_v1{threads=2,shuffle='xor'}"),
    ("RMSNormOutRowCuda_v1{N=8}", "boolean_norms", "RmsNormElementRow_v1{width=8,routine='cuda'}"),
    ("RMSNormOutRowTriton_v1{N=16}", "boolean_norms", "RmsNormElementRow_v1{width=16,routine='triton'}"),
    ("DsaRMSNormSquares_v1", "boolean_dsa_norm", "RmsNormRegisterSquares_v1"),
    ("DsaRMSNormSquareFma_v1", "boolean_dsa_norm", "RmsNormRegisterSquareAccumulate_v1"),
    ("DsaRMSNormScale_v1", "boolean_dsa_norm", "RmsNormBlockScaleGates_v1"),
    ("DsaRMSNormOut_v1", "boolean_dsa_norm", "RmsNormBlockElement_v1"),
    ("DsaRMSNormApply_v3{G=8}", "boolean_dsa_norm", "RmsNormBlockApply_v1{width=8}"),
    ("RMSNormDecodeCuda_v1", "boolean_norms_split", "RmsNormDecode_v1"),
    ("RMSNormApplyCudaVector8_v2{G=8}", "boolean_norms_split", "RmsNormApply_v1{width=8,residual=None}"),
    ("RMSNormFusedApplyCudaVector8_v2{G=8}", "boolean_norms_split", "RmsNormApply_v1{width=8,residual='add'}"),
]


@pytest.mark.parametrize("old,module,new", PIECES)
def test_pieces_lower_to_the_replaced_definitions(old, module, new):
    got = L.lower(L.parse(new))
    pin = _pin(module, old)
    assert (got.ands, got.type) == (pin["and"], pin["type"])


@pytest.mark.slow
def test_triton_norm_is_the_replaced_eps_input_norm():
    old = "RMSNormTriton_v4{N=16,SQRT=MufuSqrtFtz_v2,SCALEA=DivFullScaleA_v3,RCP=DivFullRcp_v2}"
    a, b = L.compare(old, "RmsNorm_v1{width=16,routine='triton_chunked',block=1024,warps=4,residual=None}")
    assert (a.ands, a.type) == (b.ands, b.type)


@pytest.mark.slow
def test_cuda_norm_is_the_replaced_eps_input_norm_up_to_port_order():
    row = Array(16, N.BF16)

    def body(B, S, x, res, w, eps):
        return B.call(bind(N.RmsNorm, width=16, routine="cuda_scalar", block=1024, warps=None, residual="add"), x, w, eps, res)

    ports = CompositeDefinition("RmsNormInOldPortOrder", 1, (),
                                lambda S: ((("x", row), ("res", row), ("w", row), ("eps", N.F32)), Tuple(row, row)), body,
                                doc="", conformance="exact-model-tested", register=False)
    a = L.lower(L.parse("RMSNormFusedCuda_v5{N=16,RSQRT=RsqrtApprox_v2}"))
    b = L.lower(bind(ports))
    assert (a.ands, a.type) == (b.ands, b.type)


@pytest.mark.parametrize("tokens,n,residual", [(1, 6144, None), (300, 6144, None), (1, 6144, "add"), (300, 7168, "add"),
                                               (1, 64, None)])
def test_launch_rule_is_the_vector_kernels(tokens, n, residual):
    from op_circuits.registry import cuda_rmsnorm as CR

    assert N.launch("cuda_vector", tokens, n, residual)["block"] == CR.launch_block(tokens, n, fused=residual == "add")


def test_launch_rule_of_the_other_kernels():
    from op_circuits.registry import b1

    assert N.launch("cuda_scalar", 300, 6144, "add")["block"] == min(6144, b1.FUSED_RMS_BLOCK)
    assert N.launch("triton_chunked", 1, 6144, None) == dict(width=6144, routine="triton_chunked", block=1024, warps=4,
                                                                residual=None)
    assert N.launch("triton_block", 1, 6144, None, warps=4) == dict(width=6144, routine="triton_block", block=8192, warps=4,
                                                                      residual=None)


@pytest.mark.parametrize("routine,block,residual", [("cuda_vector", 2, None), ("cuda_scalar", 16, "add")])
def test_the_scale_and_apply_cut_is_the_norm(routine, block, residual):
    n, g, rows = 16, 8, 4
    x, w, res = _words(rows, n), _words(n), _words(rows, n)
    eps = np.full(rows, EPS_BITS, np.uint32)
    st = dict(width=n, routine=routine, block=block, warps=None, residual=residual)
    ins = (x, eps) + ((res,) if residual == "add" else ())
    scale = np.asarray(evaluate_words(bind(N.RmsNormScale, **st), *ins)).reshape(rows)
    want = R.rms_norm(routine, block, x, w, EPS_BITS, res if residual == "add" else None)
    apply = bind(N.RmsNormApply, width=g, residual=residual)
    for j in range(n // g):
        cols = slice(j * g, (j + 1) * g)
        part = (x[:, cols],) + ((res[:, cols],) if residual == "add" else ()) + (np.broadcast_to(w[cols], (rows, g)), scale)
        got = np.asarray(evaluate_words(apply, *part)).reshape(rows, -1)
        if residual == "add":
            assert np.array_equal(got[:, :g], want[0][:, cols]) and np.array_equal(got[:, g:], want[1][:, cols])
        else:
            assert np.array_equal(got, want[:, cols])
