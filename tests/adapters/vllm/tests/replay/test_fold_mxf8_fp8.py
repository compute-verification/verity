"""The sm_100 block-FP8 linear's two ops, folded where the record target's ``fp8_block_linear`` is DeepGEMM's sm_100 kernel:

* `fp8.PackedFp8GroupQuant`: `_C.per_token_group_fp8_quant_packed` to `Fp8GroupQuantUe8m0Byte_v1{K}`, its scale bytes written into
  the bytes of the MN-major int32 words;
* `fp8.DeepGemmMxf8Gemm`: `vllm.fp8_gemm_nt_op` to `ScaledMmMxf8Rows_v1{K,N}` over the same bytes and the weight scale's bytes, a
  byte row an output row;
* a target whose ``fp8_block_linear`` is another kernel refuses both by name;
* the weights field of a ``ue8m0_rows`` layout is the stored words' bytes, and the fold reads a weight Root of int32 words through it.
"""
from __future__ import annotations

import pytest

from verity_vllm.replay.events import (
    DispatchEnter,
    DispatchExit,
    Root,
    RunHeader,
    StepStart,
    ViewDesc,
)
from verity_vllm.replay.patterns.fp8 import DeepGemmMxf8Gemm, PackedFp8GroupQuant
from verity_vllm.replay.profiles import profile_for_case
from verity_vllm.replay.fold.resolver import (
    Compute,
    PerRow,
    Shared,
    StepContext,
    Unsupported,
    spec_label,
)
from verity_vllm.replay.fold.tree import build_trees
from verity_vllm.replay.fold.views import element_runs, le_bytes
from verity_vllm.models import model as analytic

CUDA = "cuda:0"
A_X, A_Q, A_S, A_W, A_WS, A_OUT = 101, 102, 103, 10, 11, 104
W_NAME = "model.layers.0.self_attn.fused_qkv_a_proj.weight"
WS_NAME = "model.layers.0.self_attn.fused_qkv_a_proj.weight_scale_inv"
QUANT = "_C.per_token_group_fp8_quant_packed.default"
GEMM = "vllm.fp8_gemm_nt_op.default"
PROFILES = {"b300": {"gpu": {"name": "NVIDIA B300 SXM6 AC", "compute_capability": [10, 3], "multi_processor_count": 148},
                     "target": {"compute_capability": [10, 3], "num_sms": 148, "batch_invariant": False}},
            "h200": {"gpu": {"name": "NVIDIA H200", "compute_capability": [9, 0], "multi_processor_count": 132,
                             "tuned_gemm_arch_family": "hopper"},
                     "target": {"compute_capability": [9, 0], "num_sms": 132, "batch_invariant": False}}}


def view(alloc, shape, dtype, strides=None):
    if strides is None:
        strides, acc = [], 1
        for s in reversed(shape):
            strides.append(acc)
            acc *= s
        strides = tuple(reversed(strides))
    return ViewDesc(alloc, 0, tuple(shape), tuple(strides), dtype, CUDA)


def packed(alloc, rows, K):
    """The MN-major, TMA-aligned int32 [rows, cdiv(K/128, 4)] scale tensor."""
    words = -(-(K // 128) // 4)
    return view(alloc, (rows, words), "int32", (1, -(-rows // 4) * 4))


def _ctx(M, gpu="b300"):
    p = profile_for_case("QWEN3_4B_FP8")
    hdr = RunHeader("verity-capture/log/v1", "2026-10-15T00:00:00Z", "pid", {**PROFILES[gpu], "backends": {}},
                    {"repo": "zai-org/GLM-5.3", "config": {}}, {"requests": []})
    rows = [("r0", i) for i in range(M)]
    start = StepStart(0, rows, list(range(M)), list(range(M)), {"r0": M}, {"r0": 0}, {"r0": [0]}, 16, list(range(M)), [("r0", M - 1)],
                      [M - 1], 1, M, M)
    rmap = {A_W: [Root(view(A_W, (2624, 6144), "float8_e4m3fn"), "weight", W_NAME)],
            A_WS: [Root(packed(A_WS, 2624, 6144), "weight", WS_NAME)]}
    return StepContext(hdr, start, None, [], rmap, p.config, p)


def _quant(M, K):
    args = [view(A_X, (M, K), "bfloat16"), view(A_Q, (M, K), "float8_e4m3fn"), packed(A_S, M, K), 128, 1e-10, -448.0, 448.0]
    return build_trees([DispatchEnter(1, None, 0, "forward", QUANT, "", args, {}, 7, "m"), DispatchExit(1, None)])[0][0]


def _gemm(M, K, N):
    args = [view(A_Q, (M, K), "float8_e4m3fn"), packed(A_S, M, K), view(A_W, (N, K), "float8_e4m3fn"), packed(A_WS, N, K),
            view(A_OUT, (M, N), "bfloat16"), True]
    return build_trees([DispatchEnter(1, None, 0, "forward", GEMM, "", args, {}, 7, "m"), DispatchExit(1, None)])[0][0]


@pytest.mark.parametrize("M, K", [(32, 6144), (1, 6144), (5, 256)])
def test_the_packed_quant_folds_to_the_byte_quant(M, K):
    r = PackedFp8GroupQuant().match(_quant(M, K), _ctx(M))
    assert isinstance(r, Compute), r
    assert spec_label(r.spec) == f"Fp8GroupQuantUe8m0Byte_v1{{K={K}}}" and r.rows == M
    s = r.outputs[1]
    assert isinstance(s, PerRow) and s.view.dtype == "uint8" and s.view.numel == M * (K // 128)
    m_align = -(-M // 4) * 4
    first_row = [4 * m_align * p + j for p in range(-(-(K // 128) // 4)) for j in range(min(K // 128, 4))]
    assert [o for start, n in element_runs(ViewDesc(s.view.alloc, s.view.offset, s.view.shape[1:], s.view.strides[1:], "uint8", CUDA))
            for o in range(start, start + n)] == first_row


def test_the_gemm_folds_to_the_rows_definition_over_the_served_bytes():
    M, K, N = 32, 6144, 2624
    r = DeepGemmMxf8Gemm().match(_gemm(M, K, N), _ctx(M))
    assert isinstance(r, Compute), r
    assert spec_label(r.spec) == f"ScaledMmMxf8Rows_v1{{K={K},N={N}}}" and r.rows == M
    assert [type(o).__name__ for o in r.operands] == ["PerRow", "PerRow", "Shared", "Shared"]
    ws = r.operands[3]
    assert isinstance(ws, Shared) and ws.view == le_bytes(packed(A_WS, N, K)) and ws.view.numel == N * 48
    assert r.roots == (None, None, W_NAME, WS_NAME)


@pytest.mark.parametrize("pattern, node", [(PackedFp8GroupQuant(), _quant(4, 256)), (DeepGemmMxf8Gemm(), _gemm(4, 256, 8))])
def test_another_targets_fp8_kernel_refuses_both_by_name(pattern, node):
    r = pattern.match(node, _ctx(4, "h200"))
    assert isinstance(r, Unsupported) and "linear fp8_block128" in r.reason and "deepgemm_mxf8" in r.reason, r


def test_scales_that_are_neither_whole_words_nor_one_words_first_bytes_are_refused():
    r = PackedFp8GroupQuant().match(_quant(4, 768), _ctx(4))
    assert isinstance(r, Unsupported) and "output_s_packed" in r.reason, r


def test_the_ue8m0_rows_layout_is_the_stored_bytes():
    C = {"H": 6144, "Q_LORA": 2048, "INDEX_HEADS": 32, "INDEX_HEAD_DIM": 128, "FP8_BLOCK": 128}
    blocks = dict(analytic.mla_indexer_weights_type(C).fields)["wq_b_ws"]
    rows = dict(analytic.mla_indexer_weights_type({**C, "FP8_WEIGHT_SCALES": "ue8m0_rows"}).fields)["wq_b_ws"]
    assert (blocks.n, blocks.elem.n, blocks.homogeneous_width()) == (32, 16, 32)
    assert (rows.n, rows.elem.n, rows.homogeneous_width()) == (4096, 16, 8)
    assert rows.leaves == le_bytes(packed(A_WS, 4096, 2048)).numel
