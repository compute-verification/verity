"""DeepSeek-V4-Pro's and GLM-5.3's block-scaled FP8 linears and DeepSeek-V4's grouped `wo_a` einsum as vLLM d9105ea80 runs them on
sm_90 by default, against `registry.deepgemm`: the H200's first-hour go/no-go for binding `DeepGemmFp8Linear_v1` (M >= 32: the ue8m0
`per_token_group_quant_fp8`, then DeepGEMM `fp8_gemm_nt`), `FlashInferFp8Linear_v1` (M < 32: FlashInfer's `fp8_blockscale_gemm`,
which quantises its input itself) and `ScaledMmFp8BlockGrouped_v1` (`fp8_einsum("bhr,hdr->bhd", recipe=(1, 128, 128))`), and the
load-time weight processing whose words they bind as derived Inputs (`kernels.deepgemm_twins`).

One GPU process writes `<out>/deepgemm_capture.json`, the property record `deepgemm_capture` (`records.property_record`), and
prints one line per case and then `DEEPGEMM GO` or `NO-GO`.  `ok` (GO) = every check below.  The device gate runs first and
nothing else runs when it fails (exit 3).  vLLM runs with DeepGEMM on (`VLLM_USE_DEEP_GEMM=1`, `VLLM_USE_DEEP_GEMM_E8M0=1`,
`VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=1`: the defaults on Hopper) and not batch invariant, so M < 32 takes FlashInfer's branch;
`--batch-invariant` sends every M to DeepGEMM's (flashinfer.py:309-310).  GLM-5.3's engine runs these defaults too (its row's
target declares no `fp8_block_gemm`; capture map `fp8-block-linear-deepgemm`), so its shapes run here as it serves them.
A phase that raises records its error and fails the verdict without stopping the others.

  gate       `fa2_target_capture_gpu.gate`: driver, cc 9.0, 132 SMs (an H200).
  selection  `init_fp8_linear_kernel` with Fp8LinearMethod's keys for 128x128 blocks (fp8.py:276-287) under a model config (DeepGEMM's
             `can_implement` reads one, deep_gemm.py:69-76) selects FlashInferFp8DeepGEMMDynamicBlockScaledKernel at every shape,
             `is_deep_gemm_e8m0_used()` holds, and `compute_fp8_einsum_recipe()` is ((1, 128, 128), False).
  mufu       `fa2_target_capture_gpu.mufu`: this GPU's `rcp.approx.ftz` table is core's `MufuRcpFtz_v1` table (FlashInfer's quantiser
             is built with -use_fast_math: its scale is MUFU.RCP + FMUL.FTZ).
  linear     each model's FP8 linears as one TP8 rank runs them (`LINEARS`) on one layer of random e4m3 weights and served-format scales
             (DeepSeek-V4: e8m0 bytes; GLM-5.3: f32, with `BAND_SCALES` planted) after the selected kernel's
             `process_weights_after_loading`, at M in the shape's sweep (`sweep_for`: `LINEAR_M` densely, then both sides of every
             m where `kernels.deepgemm_schedule` says the launch configuration changes, and `MAX_M` = 1024): `apply_weights`,
             twice, with the branch's module globals tapped (flashinfer.py:252-299).  The branch taken, its operands, and every
             compared output word against `DeepGemmFp8Linear_v1{K,N}` (the quant's (q, s) against `Fp8GroupQuantUe8m0_v1`, the
             GEMM over the kernel's own (q, s); twins `deepgemm_twins.ue8m0_group_quant_row`,
             `derived_rows.scaled_mm_fp8_block_row`) or `FlashInferFp8Linear_v1{K,N}` (twin
             `deepgemm_twins.flashinfer_linear_row`).  Up to M = `FULL_ROWS` every row is compared; past it `sample_rows` picks
             the planted rows, both sides of every possible block_m tile edge and the last (the kernel has no split-K and
             accumulates k ascending, so a word's math is partition-invariant; the launch configuration itself is held below).
  weights    every 128x128 block of every processed weight against the twin of its processing: DeepSeek-V4's bytes unchanged and
             scales `upcast_e8m0`, GLM-5.3's `requant_weight_ue8m0` (a block whose `amax / 448` is in `requant_band` is the GPU's
             division and log2's to decide: counted, not claimed).
  einsum     DeepSeek-V4's `wo_a` at TP8 (H = 2 groups, K = 4096, N = 1024) through the model's own `deep_gemm_fp8_o_proj`
             (o_proj.py:28-73) with `fused_inv_rope_fp8_quant` and `fp8_einsum` tapped, twice, at M in its sweep (`einsum_sweep`:
             `EINSUM_M` densely, the batched GEMM's boundaries from M = 1, and 1024): every compared output word against
             `ScaledMmFp8BlockGrouped_v1{2,4096,1024,128}` over the einsum's own operands (twin
             `deepgemm_twins.scaled_mm_fp8_block_grouped_row`, rows sampled past `FULL_ROWS` as in linear); its weight through the
             selected kernel's `is_bmm` processing.
  schedule   each DeepGEMM launch's layout as `kernels.deepgemm_schedule.best_config` predicts it at the gate's SM count, and the
             distinct template-argument lists those layouts JIT (`schedule`).
  jit        every kernel DeepGEMM's JIT generated in the run (`DG_JIT_CACHE_DIR`'s `kernel.cu`): each GEMM `sm90_fp8_gemm_1d2d_impl`
             at BLOCK_K 128, `GemmType::Normal` (fp8_gemm_nt) or `GemmType::Batched` (fp8_einsum), bf16 out, the identity epilogue,
             and one of the schedule's predicted argument lists; every prediction generated; otherwise only `transpose_fp32`, which
             puts an activation's f32 scales in TMA-aligned MN-major layout.
  reference  on a sample of the rows, the plain-integer reference (`verity.circuits.evaluation.evaluate`) of
             `fp8.ScaledMmFp8BlockCoordinate_v1{K,128}` at three columns, `Fp8GroupQuantUe8m0_v1{K,128}` and
             `FlashInferFp8Quant1x128_v1{K}`, which the twins must equal; on a non-finite column, the coordinate's word must be the GPU's.
  bind       the Programs bind at every shape.

The activation rows (`_activation`): randn * 2^U(-3, 3); from M >= 4, row 1 zero, row 2 one outlier over tiny values, row 3 bf16
subnormals; from M >= 8, row 4 bf16 subnormals with each 128-group's lane-0 elements (x[0], x[1], x[64], x[65]) zero.  FlashInfer's
quantiser compares with `setp.lt.ftz`, so row 3's groups take lane 0's subnormal as amax and scale +inf (every word NaN: the twins
flag it non-finite, and the GPU's words there must be non-finite), and row 4's take amax 0 and scale 1 (every word zero).  DeepGEMM's
eps (1e-10) keeps both finite.

GO needs 0 mismatches and 0 unresolved words (a word the twin flags non-finite whose GPU word is finite), every reference equal, every
resolved weight block equal, deterministic reruns, the expected branch with the expected operands at every M, and the JIT kernels:
every generated GEMM at a predicted launch configuration and every predicted configuration generated.

On cc 10.x (`--want-cc 10.3 --want-sms 148`, a B300) the capture runs GLM-5.3's linears through sm_100's path and against
`DeepGemmFp8LinearMxf8_v1`: selection is `DeepGemmFp8BlockScaledMMKernel` at every shape (`use_deep_gemm_e8m0`, its quantiser
`use_ue8m0`, `column_major_scales` and `tma_aligned_scales`); linear taps the kernel's `apply_block_scaled_mm` (one call an
`apply_weights`, branch `mxf8`), decodes its int32-packed UE8M0 activation scales to bytes and compares (q, s) with
`Fp8GroupQuantUe8m0Byte_v1` and the words with `ScaledMmMxf8Block_v1` (twin `deepgemm_twins.scaled_mm_mxf8_block_rows`, which
flags no word non-finite) at M in `SM100_LINEAR_M`; weights holds the processed weight to `requant_weight_ue8m0` and each row's
scale bytes to its block's; jit admits only `sm100_fp8_fp4_gemm_1d1d_impl` GEMMs (Normal, e4m3 x e4m3 -> bf16, the identity
epilogue) and `transpose_and_pack_fp32_into_ue8m0`.  The mufu, einsum and schedule phases are sm_90's and do not run.

    cd adapters/vllm; PY=/workspace/venv312/bin/python     # PYTHONPATH as pod_bootstrap.sh sets it
    $PY tests/properties/deepgemm_capture_gpu.py --out DIR [--scratch DIR] [--quick] [--batch-invariant] [--only PHASES]
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import importlib
import json
import multiprocessing
import os
import re
import sys
import tempfile
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.evaluation.batch import type_shape

from tests.properties import fa2_target_capture_gpu as C
from tests.properties import fa_tap_exactness_gpu as G
from tests.properties import glm53_block_fp8_capture_gpu as B
from verity_vllm.definitions.numerics import deepgemm_schedule as S
from verity_vllm.definitions.numerics import deepgemm_twins as T
from verity_vllm.definitions.numerics import derived_rows as R
from verity_vllm.definitions.registry import deepgemm as DG
from verity_vllm.definitions.registry import fp8 as F
from verity_vllm.records.property_record import seal as seal_record

SCHEMA = "verity-vllm/deepgemm-capture/v2"
RECORD = "deepgemm_capture.json"
GROUP = 128
KERNEL = "FlashInferFp8DeepGEMMDynamicBlockScaledKernel"
#: DeepSeek-V4-Pro's dense FP8 linears as one TP8 rank runs them, (name, K, N): hidden 7168, q_lora 1536, one 512-wide KV head, 128
#: heads of 512 (16 per rank), the indexer's 64 heads of 128 (replicated), 16 output groups of o_lora 1024 (2 per rank), and the
#: shared expert's 3072 column- then row-parallel.
DSV4_LINEARS = (("fused_wqa_wkv", 7168, 1536 + 512), ("wq_b", 1536, 16 * 512), ("indexer.wq_b", 1536, 64 * 128), ("wo_b", 2 * 1024, 7168),
                ("shared_experts.gate_up_proj", 7168, 2 * 3072 // 8), ("shared_experts.down_proj", 3072 // 8, 7168))
#: GLM-5.3's dense FP8 linears as one TP8 rank runs them, (name, K, N): hidden 6144, 64 heads (8 per rank), q_lora 2048, kv_lora 512,
#: qk nope 192 + rope 64, v 256; the indexer's wq_b 32 x 128, replicated; dense intermediate 12288 and one shared expert of 2048,
#: column- then row-parallel.  kv_b_proj runs on the dense-MHA prefill route (its absorbed decode forms are bf16), and the indexer's
#: wk + weights_proj is bf16.
GLM53_LINEARS = (("fused_qkv_a_proj", 6144, 2048 + 512 + 64), ("q_b_proj", 2048, 8 * (192 + 64)), ("kv_b_proj", 512, 8 * (192 + 256)),
                 ("o_proj", 8 * 256, 6144), ("indexer.wq_b", 2048, 32 * 128), ("mlp.gate_up_proj", 6144, 2 * 12288 // 8),
                 ("mlp.down_proj", 12288 // 8, 6144), ("shared_experts.gate_up_proj", 6144, 2 * 2048 // 8),
                 ("shared_experts.down_proj", 2048 // 8, 6144))
#: model -> (its linears, its checkpoint's scale format, its `model_type`)
MODELS = {"dsv4": (DSV4_LINEARS, "e8m0", "deepseek_v4"), "glm53": (GLM53_LINEARS, "f32", "glm_moe_dsa")}
#: DeepSeek-V4's `wo_a` at TP8: (H local groups, K = 8 heads x 512, N = o_lora_rank), its heads per group and head split
EINSUM = (2, 8 * 512, 1024)
HEADS_PER_GROUP, NOPE, ROPE, MAX_POS = 8, 448, 64, 4096
#: the dense base of every linear's sweep: either side of the branch point (M < 32), the decode batch of one and a prefill of
#: 256; `sweep_for` adds both sides of every launch-configuration boundary up to `MAX_M` (`deepgemm_schedule.sweep_ms`)
LINEAR_M = (1, 8, 16, 31, 32, 64, 256)
EINSUM_M = (1, 31, 64)
QUICK_LINEAR_M, QUICK_EINSUM_M = (1, 32), (1,)
#: the largest swept batch: vLLM's default `max_num_seqs` on this class of GPU
MAX_M = 1024
#: every row is compared up to this M; past it `sample_rows` picks the compared rows
FULL_ROWS = 256
#: DeepSeek-V4's e8m0 scale bytes: 2^-15 .. 2^-3
E8M0_LO, E8M0_HI = 112, 124
#: GLM-5.3 block scales planted on the first blocks (each with a 448 in it, so amax / 448 is about the scale): a power of two, one and
#: three ulps above one, one ulp below one, all four in `requant_band`, and one outside it
BAND_SCALES = (0x3A800000, 0x3B000001, 0x3B000003, 0x3B7FFFFF, 0x3C000010)
#: the weight-block rows per weights comparison job
JOB_BLOCK_ROWS = 8
PHASES = ("mufu", "linear", "einsum")
JIT = re.compile(r"&(\w+)<(.*?)>\);", re.S)
GEMM_IMPL = "sm90_fp8_gemm_1d2d_impl"
#: the one layout kernel sm_90's path may JIT: an f32 1x128 activation scale made MN-major and TMA-aligned (layout.hpp:40-42)
LAYOUT_IMPL = "transpose_fp32"
#: sm_100's linear kernel, its GEMM and its one layout kernel (the weight scales' f32 -> packed UE8M0 transform)
KERNEL_SM100 = "DeepGemmFp8BlockScaledMMKernel"
GEMM_IMPL_SM100 = "sm100_fp8_fp4_gemm_1d1d_impl"
LAYOUT_IMPL_SM100 = "transpose_and_pack_fp32_into_ue8m0"
#: the batches sm_100's linears run at: decode, both sides of 32 and the tile sizes up to `MAX_M`
SM100_LINEAR_M = (1, 8, 16, 31, 32, 64, 128, 256, 257, 512, MAX_M)
SM100_MODELS = ("glm53",)
SM100_QUANT = {"use_ue8m0": True, "column_major_scales": True, "tma_aligned_scales": True}


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


# ------------------------------------------------------------------------------------------------------------------------- env
def environment(batch_invariant: bool, work: Path) -> dict[str, str]:
    """DeepGEMM on with its ue8m0 scales and FlashInfer's M < 32 branch (vllm/envs.py defaults on Hopper, set explicitly), set before
    vLLM is imported; DeepGEMM's JIT cache in the scratch directory (vLLM keeps a set `DG_JIT_CACHE_DIR`, deep_gemm.py:266-270)."""
    env = {"VLLM_USE_DEEP_GEMM": "1", "VLLM_USE_DEEP_GEMM_E8M0": "1", "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER": "1",
           "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_BATCH_INVARIANT": "1" if batch_invariant else "0",
           "TRITON_CACHE_DIR": str(work / "triton_cache"), "DG_JIT_CACHE_DIR": str(work / "deep_gemm")}
    os.environ.update(env)
    return env


@contextlib.contextmanager
def model_config(cfg, model_type: str):
    """``cfg.model_config`` a stub for the duration: DeepGEMM's `can_implement` refuses without one and reads only
    `hf_text_config.model_type` (for its Blackwell exclusions); `dtype` is what Fp8LinearMethod's input dtype would be."""
    import torch

    stub = types.SimpleNamespace(hf_text_config=types.SimpleNamespace(model_type=model_type), dtype=torch.bfloat16)
    old = cfg.model_config
    object.__setattr__(cfg, "model_config", stub)
    try:
        yield
    finally:
        object.__setattr__(cfg, "model_config", old)


# ------------------------------------------------------------------------------------------------------------------ operands
def _activation(gen, M: int, K: int):
    """`glm53_block_fp8_capture_gpu._activation`, and from M >= 8 row 4: row 3's subnormals with each group's lane-0 elements zero."""
    import torch

    x = B._activation(gen, M, K)
    if M >= 8:
        x[4] = x[3]
        x[4].view(-1, GROUP)[:, torch.tensor([0, 1, 64, 65], device=x.device)] = 0
    return x.contiguous()


def plant_band(w, ws) -> list[list[int]]:
    """`BAND_SCALES` on the first weight blocks in row-major order, each block holding a 448 (0x7E) at its first word; the blocks."""
    import torch

    kb = ws.shape[1]
    blocks = [[i // kb, i % kb] for i in range(min(len(BAND_SCALES), ws.numel()))]
    for (bn, bk), word in zip(blocks, BAND_SCALES):
        ws[bn, bk] = torch.tensor([word], dtype=torch.int32).view(torch.float32)[0]
        w.view(torch.uint8)[bn * GROUP, bk * GROUP] = 0x7E
    return blocks


def _weights(gen, fmt: str, N: int, K: int):
    """Random e4m3 weights [N, K] and their block scales [cdiv(N, 128), K/128] in the checkpoint's format."""
    import torch

    w = B._e4m3(gen, (N, K))
    if fmt == "e8m0":
        ws = torch.randint(E8M0_LO, E8M0_HI + 1, (cdiv(N, GROUP), K // GROUP), generator=gen, device="cuda", dtype=torch.uint8)
        return w, ws.view(torch.float8_e8m0fnu), []
    ws = B._scales(gen, (cdiv(N, GROUP), K // GROUP), -12, -6)
    return w, ws, plant_band(w, ws)


def _raw_scales(ws) -> np.ndarray:
    import torch

    return B._u8(ws) if ws.dtype == torch.float8_e8m0fnu else B._u32(ws)


def _kernel(K: int, N: int):
    import torch
    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
        create_fp8_quant_key,
    )

    return init_fp8_linear_kernel(activation_quant_key=create_fp8_quant_key(static=False, group_shape=GroupShape(1, GROUP)),
                                  weight_quant_key=create_fp8_quant_key(static=True, group_shape=GroupShape(GROUP, GROUP)),
                                  input_dtype=torch.bfloat16, out_dtype=torch.bfloat16, weight_shape=(N, K))


def _layer(w, ws, bmm: int = 0):
    import torch

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(ws, requires_grad=False)
    layer.input_scale = None
    layer.weight_block_size = [GROUP, GROUP]
    if bmm:
        layer.is_bmm, layer.bmm_batch_size = True, bmm
    return layer


# ------------------------------------------------------------------------------------------------------------------- selection
def selection_sm100(cfg) -> dict[str, Any]:
    """sm_100's selection: `DeepGemmFp8BlockScaledMMKernel` at every one of `SM100_MODELS`' shapes, with its UE8M0 quantiser."""
    from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

    rec: dict[str, Any] = {"linears": {}}
    for model in SM100_MODELS:
        shapes, _, model_type = MODELS[model]
        with model_config(cfg, model_type):
            for name, K, N in shapes:
                k = _kernel(K, N)
                quant = getattr(k, "quant_fp8", None)
                rec["linears"][f"{model}/{name}"] = {"kernel": type(k).__name__, "use_deep_gemm_e8m0": getattr(k, "use_deep_gemm_e8m0", None),
                                                     "quant": {f: getattr(quant, f, None) for f in SM100_QUANT}}
    rec["e8m0_used"] = bool(is_deep_gemm_e8m0_used())
    rec["ok"] = rec["e8m0_used"] and all(v["kernel"] == KERNEL_SM100 and v["use_deep_gemm_e8m0"] is True and v["quant"] == SM100_QUANT
                                         for v in rec["linears"].values())
    return rec


def selection(cfg) -> dict[str, Any]:
    from vllm.models.deepseek_v4.nvidia.ops.o_proj import compute_fp8_einsum_recipe
    from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

    rec: dict[str, Any] = {"linears": {}}
    for model, (shapes, _, model_type) in MODELS.items():
        with model_config(cfg, model_type):
            for name, K, N in shapes + ((("wo_a", EINSUM[1], EINSUM[0] * EINSUM[2]),) if model == "dsv4" else ()):
                k = _kernel(K, N)
                rec["linears"][f"{model}/{name}"] = {"kernel": type(k).__name__,
                                                     "use_deep_gemm_e8m0": getattr(getattr(k, "fallback", None), "use_deep_gemm_e8m0", None)}
    recipe, tma = compute_fp8_einsum_recipe()
    rec["e8m0_used"] = bool(is_deep_gemm_e8m0_used())
    rec["einsum_recipe"], rec["tma_aligned_scales"] = list(recipe), bool(tma)
    rec["ok"] = (rec["e8m0_used"] and rec["einsum_recipe"] == [1, GROUP, GROUP] and not rec["tma_aligned_scales"]
                 and all(v["kernel"] == KERNEL and v["use_deep_gemm_e8m0"] is True for v in rec["linears"].values()))
    return rec


def mufu_rcp_ok(m: dict[str, Any]) -> bool:
    """Every build of the MUFU probe measured core's rcp table (ex2 is FA2's concern, not this capture's)."""
    builds = m.get("builds") or {}
    return bool(builds) and all(b.get("rcp_sha256") == m["library"]["rcp"] and b.get("verify", {}).get("rcp_mismatches") == 0
                                for b in builds.values())


# ------------------------------------------------------------------------------------------------------------------------ taps
class Taps:
    """Wraps module globals of vLLM modules: each call's name, keyword arguments, operands and outputs (cloned when written)."""

    def __init__(self, module: str, names: tuple[str, ...]):
        self.module, self.names = module, names
        self.calls: list[dict[str, Any]] = []

    def __enter__(self):
        self.mod = importlib.import_module(self.module)
        self.inner = {n: getattr(self.mod, n) for n in self.names}
        for n in self.names:
            setattr(self.mod, n, self._tap(n))
        return self

    def __exit__(self, *exc):
        for n, f in self.inner.items():
            setattr(self.mod, n, f)

    def _tap(self, name: str):
        inner = self.inner[name]

        def tap(*args, **kw):
            out = inner(*args, **kw)
            self.calls.append({"op": name, "args": args, "kw": kw, "out": _clone(out)})
            return out
        return tap


def _clone(out):
    if isinstance(out, tuple):
        return tuple(_clone(o) for o in out)
    return out.contiguous().clone() if hasattr(out, "clone") else out


LINEAR_TAPS = ("vllm.model_executor.kernels.linear.scaled_mm.flashinfer",
               ("per_token_group_quant_fp8", "fp8_gemm_nt", "flashinfer_fp8_blockscale_gemm"))
EINSUM_TAPS = ("vllm.models.deepseek_v4.nvidia.ops.o_proj", ("fused_inv_rope_fp8_quant", "fp8_einsum"))
BRANCHES = {("per_token_group_quant_fp8", "fp8_gemm_nt"): "deepgemm", ("flashinfer_fp8_blockscale_gemm",): "flashinfer"}


def branch_of(calls: list[dict[str, Any]]) -> str:
    ops = tuple(c["op"] for c in calls)
    return BRANCHES.get(ops, "other:" + ",".join(ops))


def _same(a, b) -> bool:
    return a.data_ptr() == b.data_ptr() and tuple(a.shape) == tuple(b.shape)


def _equal(a, b) -> bool:
    """Bit for bit: `torch.equal` compares values, and FlashInfer's all-NaN rows (row 3) would never equal themselves."""
    import torch

    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32}
    return (a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
            and torch.equal(a.contiguous().view(ints[a.element_size()]), b.contiguous().view(ints[b.element_size()])))


def branch_operands_ok(calls: list[dict[str, Any]], branch: str, x, layer, out) -> bool:
    """The branch's calls read the layer's processed weights and the input, with flashinfer.py:252-299's arguments, and the op's
    output is the served output."""
    import torch

    w, ws = layer.weight, layer.weight_scale_inv
    if branch == "flashinfer":
        (c,) = calls
        kw = c["kw"]
        return (_same(kw["input"], x) and _same(kw["weight"], w) and _same(kw["weight_scale"], ws) and kw["out_dtype"] == torch.bfloat16
                and _equal(c["out"], out))
    if branch == "deepgemm":
        quant, gemm = calls
        q, s = quant["out"]
        (a, sa), (b, sb), d = gemm["args"][:3]
        return (_same(quant["args"][0], x) and quant["kw"] == {"group_size": GROUP, "column_major_scales": True, "use_ue8m0": True}
                and _equal(a, q) and _equal(sa, s) and _same(b, w) and _same(sb, ws)
                and gemm["kw"] == {"is_deep_gemm_e8m0_used": True} and q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
                and list(q.shape) == list(x.shape) and list(s.shape) == [x.shape[0], x.shape[1] // GROUP] and _equal(d, out))
    return False


# ---------------------------------------------------------------------------------------------------------------------- linear
def linear_cases() -> list[tuple[str, str, int, int]]:
    return [(model, name, K, N) for model, (shapes, _, _) in MODELS.items() for name, K, N in shapes]


def linear_launches(work: Path, model: str, name: str, K: int, N: int, Ms: tuple[int, ...], seed: int,
                    batch_invariant: bool) -> tuple[list[dict], list[dict]]:
    """One linear on the GPU: its layer built and processed once, then at every M `apply_weights` twice with the branches tapped;
    returns (launch records, comparison jobs)."""
    import torch

    fmt = MODELS[model][1]
    kernel = _kernel(K, N)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w, ws, band = _weights(gen, fmt, N, K)
    raw = {"raw_w": B._u8(w), "raw_ws": _raw_scales(ws)}
    layer = _layer(w, ws)
    kernel.process_weights_after_loading(layer)
    pw, pws = layer.weight, layer.weight_scale_inv
    d = work / f"linear_{model}_{name}"
    weights = B._save(d, w=B._u8(pw), ws=B._u32(pws), **raw)
    wrec = {"phase": "weights", "model": model, "case": name, "K": K, "N": N, "fmt": fmt, "band_planted": band,
            "w_shape": list(pw.shape), "ws_shape": list(pws.shape), "ws_dtype": str(pws.dtype),
            "operands_ok": (list(pw.shape) == [N, K] and pw.dtype == torch.float8_e4m3fn and list(pws.shape) == [cdiv(N, GROUP), K // GROUP]
                            and pws.dtype == torch.float32), "deterministic": True}
    launches, jobs = [wrec], [{"phase": "weights", "model": model, "case": name, "K": K, "N": N, "fmt": fmt, "paths": weights,
                               "block_rows": [b0, b1]} for b0, b1 in _block_chunks(cdiv(N, GROUP))]
    for M in Ms:
        x = _activation(gen, M, K)
        with Taps(*LINEAR_TAPS) as tp:
            out1 = kernel.apply_weights(layer, x).clone()
            n1 = len(tp.calls)
            out2 = kernel.apply_weights(layer, x).clone()
        torch.cuda.synchronize()
        calls1, calls2 = tp.calls[:n1], tp.calls[n1:]
        branch, expected = branch_of(calls1), "deepgemm" if batch_invariant or M >= 32 else "flashinfer"
        launch = {"phase": "linear", "model": model, "case": name, "K": K, "N": N, "M": M, "kernel": type(kernel).__name__,
                  "branch": branch, "branch_expected": expected, "branch_ok": branch == expected and branch_of(calls2) == branch,
                  "deterministic": _equal(out1, out2), "out_dtype": str(out1.dtype)}
        launch["operands_ok"] = launch["branch_ok"] and branch_operands_ok(calls1, branch, x, layer, out1) and out1.dtype == torch.bfloat16
        launches.append(launch)
        rows = sample_rows(M)
        arrays = {"x": B._u16(x)[rows], "out": B._u16(out1)[rows]}
        if branch == "deepgemm":
            q, s = calls1[0]["out"]
            arrays |= {"q": B._u8(q)[rows], "s": B._u32(s)[rows]}
        job = {"phase": "linear", "model": model, "case": name, "K": K, "N": N, "M": M, "branch": branch, "row_map": rows,
               "paths": {**B._save(d / f"M{M}", **arrays), "w": weights["w"], "ws": weights["ws"]}}
        jobs += row_jobs(job, N * K // 32)
    del w, ws, layer
    torch.cuda.empty_cache()
    return launches, jobs


def ue8m0_bytes_of(packed, groups: int) -> np.ndarray:
    """A logical (rows, P) int32 tensor of packed UE8M0 scales -> (rows, groups) bytes: byte j of word p is k group 4p + j's."""
    import torch

    # at P = 1 the MN-major layout's stride (1, rows) counts as contiguous, and a byte view needs the last stride 1
    return B._u8(torch.empty(tuple(packed.shape), dtype=packed.dtype, device=packed.device).copy_(packed))[:, :groups]


def linear_launches_sm100(work: Path, model: str, name: str, K: int, N: int, Ms: tuple[int, ...], seed: int
                          ) -> tuple[list[dict], list[dict]]:
    """`linear_launches` on sm_100: the kernel's `apply_block_scaled_mm` tapped, whose (A, As) are the quantiser's outputs and whose
    (B, Bs) must be the layer's processed weight and packed scales [N, cdiv(K/128, 4)]."""
    import torch

    fmt, kb = MODELS[model][1], K // GROUP
    kernel = _kernel(K, N)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w, ws, band = _weights(gen, fmt, N, K)
    raw = {"raw_w": B._u8(w), "raw_ws": _raw_scales(ws)}
    layer = _layer(w, ws)
    kernel.process_weights_after_loading(layer)
    pw, pws = layer.weight, layer.weight_scale_inv
    d = work / f"linear_{model}_{name}"
    weights = B._save(d, w=B._u8(pw), ws=ue8m0_bytes_of(pws, kb), **raw)
    wrec = {"phase": "weights", "model": model, "case": name, "K": K, "N": N, "fmt": fmt, "layout": "sm100", "band_planted": band,
            "w_shape": list(pw.shape), "ws_shape": list(pws.shape), "ws_dtype": str(pws.dtype),
            "operands_ok": (list(pw.shape) == [N, K] and pw.dtype == torch.float8_e4m3fn and list(pws.shape) == [N, cdiv(kb, 4)]
                            and pws.dtype == torch.int32), "deterministic": True}
    launches, jobs = [wrec], [{"phase": "weights", "model": model, "case": name, "K": K, "N": N, "fmt": fmt, "layout": "sm100",
                               "paths": weights, "block_rows": [b0, b1]} for b0, b1 in _block_chunks(cdiv(N, GROUP))]
    calls: list[dict[str, Any]] = []
    inner = kernel.apply_block_scaled_mm

    def tap(A, B, As, Bs):
        out = inner(A=A, B=B, As=As, Bs=Bs)
        calls.append({"A": A.clone(), "As": As.contiguous().clone(), "B": B, "Bs": Bs, "out": out.clone()})
        return out

    kernel.apply_block_scaled_mm = tap
    try:
        for M in Ms:
            x = _activation(gen, M, K)
            calls.clear()
            out1 = kernel.apply_weights(layer, x).clone()
            n1 = len(calls)
            out2 = kernel.apply_weights(layer, x).clone()
            torch.cuda.synchronize()
            branch = "mxf8" if n1 == 1 and len(calls) == 2 else f"other:{n1},{len(calls) - n1}"
            launch = {"phase": "linear", "model": model, "case": name, "K": K, "N": N, "M": M, "kernel": type(kernel).__name__,
                      "branch": branch, "branch_expected": "mxf8", "branch_ok": branch == "mxf8",
                      "deterministic": _equal(out1, out2), "out_dtype": str(out1.dtype)}
            ok = launch["branch_ok"]
            if ok:
                c = calls[0]
                A, As = c["A"], c["As"]
                launch["A_shape"], launch["As_shape"] = list(A.shape), list(As.shape)
                ok = (_same(c["B"], pw) and _same(c["Bs"], pws) and _equal(c["out"], out1) and A.dtype == torch.float8_e4m3fn
                      and list(A.shape) == [M, K] and As.dtype == torch.int32 and list(As.shape) == [M, cdiv(kb, 4)]
                      and out1.dtype == torch.bfloat16)
            launch["operands_ok"] = bool(ok)
            launches.append(launch)
            if ok:
                rows = sample_rows(M)
                arrays = {"x": B._u16(x)[rows], "out": B._u16(out1)[rows], "q": B._u8(calls[0]["A"])[rows],
                          "s": ue8m0_bytes_of(calls[0]["As"], kb)[rows]}
                job = {"phase": "linear", "model": model, "case": name, "K": K, "N": N, "M": M, "branch": branch, "row_map": rows,
                       "paths": {**B._save(d / f"M{M}", **arrays), "w": weights["w"], "ws": weights["ws"]}}
                jobs += row_jobs(job, N * K // 32)
    finally:
        del kernel.apply_block_scaled_mm
    del w, ws, layer
    torch.cuda.empty_cache()
    return launches, jobs


def _block_chunks(nb: int) -> list[tuple[int, int]]:
    return [(b, min(nb, b + JOB_BLOCK_ROWS)) for b in range(0, nb, JOB_BLOCK_ROWS)]


def reference_rows(M: int) -> list[int]:
    return sorted({r for r in (0, 2, 3, 4, M - 1) if r < M})


def sample_rows(M: int) -> list[int]:
    """Every row up to `FULL_ROWS`; past that the compared sample: the planted rows (0..4), both sides of every multiple of 64
    (each possible block_m tile edge) and the last.  The kernel's per-word math is partition-invariant (no split-K, k ascending),
    so the sample is economy, not doubt; the launch configuration itself is held by the jit phase."""
    if M <= FULL_ROWS:
        return list(range(M))
    return sorted({0, 1, 2, 3, 4, M - 1} | {r for e in range(64, M, 64) for r in (e - 1, e)})


def row_jobs(job: dict[str, Any], cost: int) -> list[dict[str, Any]]:
    """Chunks of one launch's saved rows (``row_map``: their row numbers in the launch) whose rows cost ``cost`` lane steps each;
    the reference runs where the map hits rows 0, 2, 3, 4 and M - 1."""
    rmap, ref = job["row_map"], set(reference_rows(job["M"]))
    return [{**job, "rows": [r0, r1], "reference_rows": [i for i in range(r0, r1) if rmap[i] in ref]}
            for r0, r1 in B._chunks(len(rmap), cost)]


def _tally(rec: dict[str, Any], want: np.ndarray, nf: np.ndarray, got: np.ndarray, where: dict[str, Any]) -> None:
    """One row's words: a finite twin word must be the GPU's; a non-finite one (the twin claims no payload) must meet a non-finite
    GPU word, else it is unresolved."""
    got = np.asarray(got, dtype=np.uint16)
    bad = np.flatnonzero((want != got) & ~nf)
    gnf = (got & 0x7F80) == 0x7F80
    rec["words"] += int(want.size)
    rec["mismatch"] += int(bad.size)
    rec["nonfinite_words"] += int((nf & gnf).sum())
    rec["unresolved"] += int((nf & ~gnf).sum())
    if bad.size and rec["first_mismatch"] is None:
        rec["first_mismatch"] = {**where, "column": int(bad[0]), "want": int(want[bad[0]]), "kernel": int(got[bad[0]])}


def _reference_coords(rec: dict[str, Any], K: int, xq, sx, w, ws, want, nf, got, columns) -> None:
    """`ScaledMmFp8BlockCoordinate_v1{K,128}` at ``columns``: the twin's word where it is finite, else the GPU's."""
    fn = bind(F.ScaledMmFp8BlockCoordinate, K=K, G=GROUP)
    for n in sorted(columns):
        y = evaluate(fn, np.asarray(xq).tolist(), np.asarray(sx).tolist(), np.asarray(w[n]).tolist(), np.asarray(ws[n // GROUP]).tolist())
        rec["reference_coords"] += 1
        if nf[n]:
            rec["nonfinite_reference"] += 1
            rec["nonfinite_mismatch"] += y != (int(got[n]),)
        else:
            rec["twin_mismatch"] += y != (int(want[n]),)


def compare_linear_mxf8(job: dict[str, Any]) -> dict[str, Any]:
    """`compare_linear` on sm_100's branch: the byte quant's twin against the kernel's (q, s bytes), the mxf8 GEMM's over them (every
    word claimed: the twin is total), and on the sampled rows `ScaledMmMxf8BlockCoordinate_v1{K}` at three columns and
    `Fp8GroupQuantUe8m0Byte_v1{K}`."""
    a = B._load(job["paths"])
    K, N, rmap = job["K"], job["N"], job["row_map"]
    w, ws = np.asarray(a["w"]), np.asarray(a["ws"])[::GROUP]
    rec: dict[str, Any] = {**{k: 0 for k in TOTALS}, "first_mismatch": None}
    coord = bind(DG.ScaledMmMxf8BlockCoordinate, K=K)
    quant = bind(DG.Fp8GroupQuantUe8m0Byte, K=K)
    r0, r1 = job["rows"]
    for i in range(r0, r1):
        r = rmap[i]
        x = np.asarray(a["x"][i])
        q, s = T.ue8m0_byte_quant_row(x)
        xq, sx = np.asarray(a["q"][i]), np.asarray(a["s"][i])
        bad_q = not (np.array_equal(q, xq) and np.array_equal(s, sx))
        rec["quant_rows"] += 1
        rec["quant_mismatch"] += bad_q
        if bad_q and rec["first_mismatch"] is None:
            rec["first_mismatch"] = {"row": r, "quant": True}
        want = T.scaled_mm_mxf8_block_rows(xq[None], sx[None], w, ws)[0]
        got = np.asarray(a["out"][i])
        _tally(rec, want, np.zeros(N, dtype=bool), got, {"row": r})
        if i in job["reference_rows"]:
            for n in sorted({0, N - 1, (r * 7919) % N}):
                y = evaluate(coord, xq.tolist(), sx.tolist(), w[n].tolist(), ws[n // GROUP].tolist())
                rec["reference_coords"] += 1
                rec["twin_mismatch"] += y != (int(want[n]),)
            rec["reference_quant_rows"] += 1
            rec["twin_mismatch"] += list(evaluate(quant, x.tolist())) != q.tolist() + s.tolist()
    return {"phase": "linear", "model": job["model"], "case": job["case"], "M": job["M"], "rows": job["rows"], **rec}


def compare_linear(job: dict[str, Any]) -> dict[str, Any]:
    """Rows [r0, r1) of one linear launch: DeepGEMM's branch, the quant twin against the kernel's (q, s) and the GEMM twin over them;
    FlashInfer's, the linear's twin; the references on the sampled rows."""
    if job["branch"] == "mxf8":
        return compare_linear_mxf8(job)
    a = B._load(job["paths"])
    K, N, deep, rmap = job["K"], job["N"], job["branch"] == "deepgemm", job["row_map"]
    rec: dict[str, Any] = {**{k: 0 for k in TOTALS}, "first_mismatch": None}
    r0, r1 = job["rows"]
    for i in range(r0, r1):
        r = rmap[i]
        x = np.asarray(a["x"][i])
        if deep:
            q, s = T.ue8m0_group_quant_row(x)
            bad_q = not (np.array_equal(q, a["q"][i]) and np.array_equal(s, a["s"][i]))
            rec["quant_rows"] += 1
            rec["quant_mismatch"] += bad_q
            if bad_q and rec["first_mismatch"] is None:
                rec["first_mismatch"] = {"row": r, "quant": True}
            xq, sx = np.asarray(a["q"][i]), np.asarray(a["s"][i])
        else:
            q, s = xq, sx = T.flashinfer_quant_1x128_row(x)
        want, nf = R.scaled_mm_fp8_block_row(xq, sx, a["w"], a["ws"], G=GROUP)
        got = np.asarray(a["out"][i])
        _tally(rec, want, nf, got, {"row": r})
        if i in job["reference_rows"]:
            _reference_coords(rec, K, xq, sx, a["w"], a["ws"], want, nf, got, {0, N - 1, (r * 7919) % N})
            fn = bind(DG.Fp8GroupQuantUe8m0, K=K, G=GROUP) if deep else bind(DG.FlashInferFp8Quant1x128, K=K)
            rec["reference_quant_rows"] += 1
            rec["twin_mismatch"] += list(evaluate(fn, x.tolist())) != q.tolist() + s.tolist()
    return {"phase": "linear", "model": job["model"], "case": job["case"], "M": job["M"], "rows": job["rows"], **rec}


def compare_weights(job: dict[str, Any]) -> dict[str, Any]:
    """Weight-block rows [b0, b1) of one processed weight against the twin of its processing, block by block."""
    a = B._load(job["paths"])
    N, (b0, b1) = job["N"], job["block_rows"]
    r0, r1 = b0 * GROUP, min(N, b1 * GROUP)
    raw_w = np.asarray(a["raw_w"][r0:r1])
    if job["fmt"] == "e8m0":
        want_w, want_ws = raw_w, T.upcast_e8m0(a["raw_ws"][b0:b1])
        unres = np.zeros(want_ws.shape, dtype=bool)
    else:
        want_w, want_ws, unres = T.requant_weight_ue8m0(raw_w, np.asarray(a["raw_ws"][b0:b1]))
    nb, kb = want_ws.shape
    diff = np.zeros((nb * GROUP, kb * GROUP), dtype=bool)
    diff[:r1 - r0] = np.asarray(a["w"][r0:r1]) != want_w
    if job.get("layout") == "sm100":
        rows = np.zeros((nb * GROUP, kb), dtype=bool)
        rows[:r1 - r0] = np.asarray(a["ws"][r0:r1]) != np.repeat(T.ue8m0_bytes(want_ws), GROUP, axis=0)[:r1 - r0]
        ws_bad = rows.reshape(nb, GROUP, kb).any(axis=1)
    else:
        ws_bad = np.asarray(a["ws"][b0:b1]) != want_ws
    bad = diff.reshape(nb, GROUP, kb, GROUP).any(axis=(1, 3)) | ws_bad
    rec: dict[str, Any] = {**{k: 0 for k in TOTALS}, "first_mismatch": None}
    rec["weight_blocks"] = int((~unres).sum())
    rec["weight_mismatch"] = int((bad & ~unres).sum())
    rec["band_blocks"] = int(unres.sum())
    rec["band_agree"] = int((~bad & unres).sum())
    hit = np.argwhere(bad & ~unres)
    if hit.size:
        rec["first_mismatch"] = {"block": [b0 + int(hit[0][0]), int(hit[0][1])]}
    return {"phase": "weights", "model": job["model"], "case": job["case"], "block_rows": job["block_rows"], **rec}


# ---------------------------------------------------------------------------------------------------------------------- einsum
def einsum_launches(work: Path, Ms: tuple[int, ...], seed: int) -> tuple[list[dict], list[dict]]:
    """DeepSeek-V4's `wo_a` on the GPU: its weight [H*N, K] with e8m0 scales through the selected kernel's `is_bmm` processing, then
    at every M `deep_gemm_fp8_o_proj` (wo_b the identity), twice, with its quant and einsum tapped."""
    import torch
    from vllm.models.deepseek_v4.nvidia.ops import o_proj as OP

    H, K, N = EINSUM
    kernel = _kernel(K, H * N)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w, ws, _ = _weights(gen, "e8m0", H * N, K)
    raw = {"raw_w": B._u8(w), "raw_ws": _raw_scales(ws)}
    layer = _layer(w, ws, bmm=H)
    kernel.process_weights_after_loading(layer)
    pw, pws = layer.weight, layer.weight_scale_inv
    d, nb = work / "einsum_wo_a", cdiv(N, GROUP)
    weights = B._save(d, w=B._u8(pw).reshape(H * N, K), ws=B._u32(pws).reshape(H * nb, K // GROUP), **raw)
    wrec = {"phase": "weights", "model": "dsv4", "case": "wo_a", "K": K, "N": H * N, "fmt": "e8m0", "band_planted": [],
            "w_shape": list(pw.shape), "ws_shape": list(pws.shape), "ws_dtype": str(pws.dtype), "deterministic": True,
            "operands_ok": (list(pw.shape) == [H, N, K] and pw.dtype == torch.float8_e4m3fn and list(pws.shape) == [H, nb, K // GROUP]
                            and pws.dtype == torch.float32)}
    launches = [wrec]
    jobs = [{"phase": "weights", "model": "dsv4", "case": "wo_a", "K": K, "N": H * N, "fmt": "e8m0", "paths": weights,
             "block_rows": [b0, b1]} for b0, b1 in _block_chunks(H * nb)]
    recipe, tma = OP.compute_fp8_einsum_recipe()
    angles = torch.rand(MAX_POS, ROPE // 2, generator=gen, device="cuda", dtype=torch.float32) * 6.2831855
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    for M in Ms:
        o = (torch.randn(M, H * HEADS_PER_GROUP, NOPE + ROPE, generator=gen, device="cuda")
             * B._scales(gen, (M, 1, 1), -3, 3)).to(torch.bfloat16).contiguous()
        pos = torch.randint(0, MAX_POS, (M,), generator=gen, device="cuda", dtype=torch.int64)
        with Taps(*EINSUM_TAPS) as tp:
            z1 = OP.deep_gemm_fp8_o_proj(o, pos, cos_sin, layer, torch.nn.Identity(), n_groups=H, heads_per_group=HEADS_PER_GROUP,
                                         nope_dim=NOPE, rope_dim=ROPE, o_lora_rank=N, einsum_recipe=recipe, tma_aligned_scales=tma).clone()
            n1 = len(tp.calls)
            z2 = OP.deep_gemm_fp8_o_proj(o, pos, cos_sin, layer, torch.nn.Identity(), n_groups=H, heads_per_group=HEADS_PER_GROUP,
                                         nope_dim=NOPE, rope_dim=ROPE, o_lora_rank=N, einsum_recipe=recipe, tma_aligned_scales=tma).clone()
        torch.cuda.synchronize()
        quant, ein = tp.calls[:n1] if n1 == 2 else (None, None)
        launch = {"phase": "einsum", "model": "dsv4", "case": "wo_a", "H": H, "K": K, "N": N, "M": M, "recipe": list(recipe),
                  "calls": [c["op"] for c in tp.calls], "deterministic": _equal(z1, z2)}
        ok = quant is not None and quant["op"] == "fused_inv_rope_fp8_quant" and ein["op"] == "fp8_einsum"
        if ok:
            xq, sx = quant["out"]
            (a, sa), (b, sb), zz = ein["args"][1], ein["args"][2], ein["args"][3]
            ok = (ein["args"][0] == "bhr,hdr->bhd" and tuple(ein["kw"].get("recipe", ())) == (1, GROUP, GROUP) and _equal(a, xq)
                  and _equal(sa, sx) and _same(b, pw) and _same(sb, pws) and list(xq.shape) == [M, H, K]
                  and xq.dtype == torch.float8_e4m3fn and list(sx.shape) == [M, H, K // GROUP] and sx.dtype == torch.float32
                  and _equal(zz.reshape(M, H * N), z1) and z1.dtype == torch.bfloat16 and n1 * 2 == len(tp.calls))
        launch["operands_ok"] = bool(ok)
        launches.append(launch)
        if ok:
            rows = sample_rows(M)
            job = {"phase": "einsum", "model": "dsv4", "case": "wo_a", "H": H, "K": K, "N": N, "M": M, "row_map": rows,
                   "paths": {**B._save(d / f"M{M}", xq=B._u8(xq)[rows], sx=B._u32(sx)[rows],
                                       z=B._u16(z1).reshape(M, H, N)[rows]),
                             "w": weights["w"], "ws": weights["ws"]}}
            jobs += row_jobs(job, H * N * K // 32)
    del w, ws, layer
    torch.cuda.empty_cache()
    return launches, jobs


def compare_einsum(job: dict[str, Any]) -> dict[str, Any]:
    """Tokens [r0, r1) of one einsum launch: every group's words against the grouped twin over the einsum's own operands, the
    reference on the sampled tokens."""
    a = B._load(job["paths"])
    H, K, N, rmap = job["H"], job["K"], job["N"], job["row_map"]
    w = np.asarray(a["w"]).reshape(H, N, K)
    ws = np.asarray(a["ws"]).reshape(H, cdiv(N, GROUP), K // GROUP)
    rec: dict[str, Any] = {**{k: 0 for k in TOTALS}, "first_mismatch": None}
    r0, r1 = job["rows"]
    for i in range(r0, r1):
        t = rmap[i]
        want, nf = T.scaled_mm_fp8_block_grouped_row(a["xq"][i], a["sx"][i], w, ws, G=GROUP)
        for h in range(H):
            got = np.asarray(a["z"][i, h])
            _tally(rec, want[h], nf[h], got, {"row": t, "group": h})
            if i in job["reference_rows"]:
                _reference_coords(rec, K, a["xq"][i, h], a["sx"][i, h], w[h], ws[h], want[h], nf[h], got, {0, N - 1, (t * 7919 + h) % N})
    return {"phase": "einsum", "model": job["model"], "case": job["case"], "M": job["M"], "rows": job["rows"], **rec}


def compare(job: dict[str, Any]) -> dict[str, Any]:
    try:
        return {"linear": compare_linear, "weights": compare_weights, "einsum": compare_einsum}[job["phase"]](job)
    except Exception as e:  # noqa: BLE001
        return {"phase": job["phase"], "model": job["model"], "case": job["case"], "M": job.get("M"), "error": B._error(e)}


# --------------------------------------------------------------------------------------------------------- schedule, jit and bind
def sweep_for(K: int, N: int, sms: int, from_one: bool) -> tuple[int, ...]:
    """One linear's batch sweep: `LINEAR_M` densely, both sides of every launch-configuration boundary and `MAX_M`
    (`deepgemm_schedule.sweep_ms`).  Boundaries below the branch point can't launch DeepGEMM, so the scan starts at 32 unless
    `--batch-invariant` sends every M there (``from_one``)."""
    return S.sweep_ms(LINEAR_M, N, K, num_sms=sms, lo=1 if from_one else 32, hi=MAX_M)


def einsum_sweep(sms: int) -> tuple[int, ...]:
    """The einsum's batch sweep: `EINSUM_M` densely, every boundary of its batched GEMM from M = 1, and `MAX_M`."""
    H, K, N = EINSUM
    return S.sweep_ms(EINSUM_M, N, K, num_sms=sms, num_groups=H, batched=True, lo=1, hi=MAX_M)


def schedule(launches: list[dict[str, Any]], sms: int) -> dict[str, Any]:
    """Each DeepGEMM launch's predicted layout (`deepgemm_schedule.best_config`) and the distinct template-argument lists the JIT
    must have generated, exactly: the jit phase holds the cache to these."""
    preds: list[list[str]] = []
    configs: dict[str, Any] = {}
    for x in launches:
        if x["phase"] == "linear" and x["branch"] == "deepgemm":
            cfg = S.best_config(x["M"], x["N"], x["K"], num_sms=sms)
            args = S.template_args(x["N"], x["K"], num_groups=1, num_sms=sms, gemm_type="Normal", config=cfg)
        elif x["phase"] == "einsum":
            cfg = S.best_config(x["M"], x["N"], x["K"], num_sms=sms, num_groups=x["H"], batched=True)
            args = S.template_args(x["N"], x["K"], num_groups=x["H"], num_sms=sms, gemm_type="Batched", config=cfg)
        else:
            continue
        configs[_case(x)] = cfg._asdict()
        if args not in preds:
            preds.append(args)
    return {"num_sms": sms, "configs": configs, "predicted": preds, "ok": True}


def _args_match(gen: list[str], pred: list[str]) -> bool:
    """A generated instantiation against a prediction: every argument exact, except the compiled dims m, n, k (indices 1-3), where
    the JIT may leave a dim runtime ("0": `get_compiled_dim`'s default is m runtime, and `set_ignore_compile_dims` zeroes all
    three) or compile one the prediction left runtime."""
    return len(gen) == len(pred) and all(g == p or (i in (1, 2, 3) and (g == "0" or (p == "0" and g.isdigit())))
                                         for i, (g, p) in enumerate(zip(gen, pred)))


def jit(cache: Path, predicted: list[list[str]]) -> dict[str, Any]:
    """Every kernel DeepGEMM's JIT generated under ``cache`` (one directory per kernel, its `kernel.cu`), as its template and its
    arguments (sm90_fp8_gemm_1d2d.hpp:34-68): each GEMM `sm90_fp8_gemm_1d2d_impl` at BLOCK_K 128, Normal or Batched, bf16 out,
    the identity epilogue, and one of the launches' ``predicted`` argument lists; every prediction generated (``unlaunched``
    empty); besides the GEMMs only `transpose_fp32` (smxx_layout.hpp:25-37)."""
    kernels = {}
    for f in sorted(glob.glob(str(cache / "**" / "kernel.cu"), recursive=True)):
        m = JIT.search(Path(f).read_text(errors="replace"))
        name, args = (m.group(1), [s.strip() for s in m.group(2).split(",")]) if m else (None, [])
        k: dict[str, Any] = {"impl": name, "args": args}
        k["ok"] = name == LAYOUT_IMPL or (name == GEMM_IMPL and len(args) == 20 and args[7] == str(GROUP)
                                          and args[17] in ("GemmType::Normal", "GemmType::Batched")
                                          and args[18] == "cutlass::bfloat16_t" and args[19] == "epilogue::transform::EpilogueIdentity"
                                          and any(_args_match(args, p) for p in predicted))
        kernels[str(Path(f).relative_to(cache))] = k
    gemms = [k for k in kernels.values() if k["impl"] == GEMM_IMPL]
    unlaunched = [p for p in predicted if not any(_args_match(k["args"], p) for k in gemms)]
    return {"files": len(kernels), "gemms": len(gemms), "layouts": sum(k["impl"] == LAYOUT_IMPL for k in kernels.values()),
            "kernels": kernels, "gemm_types": sorted({k["args"][17] for k in gemms if k["ok"]}),
            "predicted": len(predicted), "unlaunched": unlaunched,
            "ok": bool(gemms) and not unlaunched and all(k["ok"] for k in kernels.values())}


def jit_sm100(cache: Path) -> dict[str, Any]:
    """`jit` on sm_100: each GEMM `sm100_fp8_fp4_gemm_1d1d_impl`, `GemmType::Normal`, e4m3 x e4m3 -> bf16 with the identity
    epilogue; otherwise only `transpose_and_pack_fp32_into_ue8m0`.  Its launch configurations are not predicted."""
    kernels = {}
    for f in sorted(glob.glob(str(cache / "**" / "kernel.cu"), recursive=True)):
        m = JIT.search(Path(f).read_text(errors="replace"))
        name, args = (m.group(1), [s.strip() for s in m.group(2).split(",")]) if m else (None, [])
        k: dict[str, Any] = {"impl": name, "args": args}
        k["ok"] = name == LAYOUT_IMPL_SM100 or (name == GEMM_IMPL_SM100 and "GemmType::Normal" in args and args[-4:] == [
            "cutlass::float_e4m3_t", "cutlass::float_e4m3_t", "cutlass::bfloat16_t", "epilogue::transform::EpilogueIdentity"])
        kernels[str(Path(f).relative_to(cache))] = k
    gemms = [k for k in kernels.values() if k["impl"] == GEMM_IMPL_SM100]
    return {"files": len(kernels), "gemms": len(gemms), "layouts": sum(k["impl"] == LAYOUT_IMPL_SM100 for k in kernels.values()),
            "kernels": kernels, "gemm_types": ["GemmType::Normal"] if gemms else [], "predicted": 0, "unlaunched": [],
            "ok": bool(gemms) and all(k["ok"] for k in kernels.values())}


def bind_check_sm100() -> dict[str, Any]:
    """sm_100's Programs bind at every one of `SM100_MODELS`' shapes, with UE8M0 bytes for the scales."""
    out: dict[str, Any] = {}
    for model in SM100_MODELS:
        for _, K, N in MODELS[model][0]:
            params, ret = bind(DG.DeepGemmFp8LinearMxf8, K=K, N=N).signature()
            out[f"DeepGemmFp8LinearMxf8_v1{{K={K},N={N}}}"] = (list(type_shape(dict(params)["ws"])) == [cdiv(N, GROUP), K // GROUP]
                                                               and [list(type_shape(t)) for t in ret.fields] == [[K], [K // GROUP], [N]])
    return {"bindings": out, "ok": all(out.values())}


def bind_check() -> dict[str, Any]:
    """The Programs bind at every shape, with the weight-scale rows each reads."""
    out: dict[str, Any] = {}
    for shapes, _, _ in MODELS.values():
        for _, K, N in shapes:
            for fam in (DG.DeepGemmFp8Linear, DG.FlashInferFp8Linear):
                params, _ = bind(fam, K=K, N=N).signature()
                out[f"{fam.name}_v1{{K={K},N={N}}}"] = list(type_shape(dict(params)["ws"])) == [cdiv(N, GROUP), K // GROUP]
            for key, fn in ((f"Fp8GroupQuantUe8m0_v1{{K={K},G={GROUP}}}", bind(DG.Fp8GroupQuantUe8m0, K=K, G=GROUP)),
                            (f"FlashInferFp8Quant1x128_v1{{K={K}}}", bind(DG.FlashInferFp8Quant1x128, K=K))):
                _, ret = fn.signature()
                out[key] = [list(type_shape(t)) for t in ret.fields] == [[K], [K // GROUP]]
    H, K, N = EINSUM
    params, ret = bind(DG.ScaledMmFp8BlockGrouped, H=H, K=K, N=N, G=GROUP).signature()
    p = dict(params)
    out[f"ScaledMmFp8BlockGrouped_v1{{H={H},K={K},N={N},G={GROUP}}}"] = (
        list(type_shape(p["xq"])) == [H, K] and list(type_shape(p["sx"])) == [H, K // GROUP] and list(type_shape(p["w"])) == [H, N, K]
        and list(type_shape(p["ws"])) == [H, N // GROUP, K // GROUP] and list(type_shape(ret)) == [H, N])
    return {"bindings": out, "ok": all(out.values())}


# ------------------------------------------------------------------------------------------------------------------------- run
TOTALS = ("words", "mismatch", "unresolved", "nonfinite_words", "quant_rows", "quant_mismatch", "reference_coords",
          "reference_quant_rows", "twin_mismatch", "nonfinite_reference", "nonfinite_mismatch", "weight_blocks", "weight_mismatch",
          "band_blocks", "band_agree")


def _launch_ok(x: dict[str, Any]) -> bool:
    return bool(x["deterministic"] and x.get("operands_ok") is True and x.get("branch_ok", True))


def _words_ok(t: dict[str, Any]) -> bool:
    return (t["words"] > 0 and t["mismatch"] == 0 and t["unresolved"] == 0 and t["quant_mismatch"] == 0 and t["reference_coords"] > 0
            and t["twin_mismatch"] == 0 and t["nonfinite_mismatch"] == 0)


def _weights_ok(t: dict[str, Any]) -> bool:
    return t["weight_blocks"] > 0 and t["weight_mismatch"] == 0


def _case(x: dict[str, Any]) -> str:
    return f"{x['phase']}/{x['model']}/{x['case']}" + ("" if x["phase"] == "weights" else f"/M{x['M']}")


def _case_ok(key: str, c: dict[str, Any], errors: list[str]) -> bool:
    t, phase = c["totals"], key.split("/")[0]
    if phase == "weights":
        good = _weights_ok(t)
    else:
        good = _words_ok(t) and (phase == "einsum" or t["reference_quant_rows"] > 0) and (c["branch"] not in ("deepgemm", "mxf8") or t["quant_rows"] > 0)
    return c["launches_ok"] and good and not errors


def cases(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each case's own verdict (a linear or the einsum at one M, or one weight's processing): its launch's checks and its words,
    so a NO-GO names what failed."""
    out: dict[str, dict[str, Any]] = {}
    c: dict[str, Any] | None
    for x in doc["launches"]:
        c = out.setdefault(_case(x), {"launches_ok": True, "branch": x.get("branch"), "totals": {k: 0 for k in TOTALS}})
        c["launches_ok"] = c["launches_ok"] and _launch_ok(x)
    for e in doc["errors"]:
        if e.split("/")[0] in ("linear", "einsum", "weights") and e not in out:
            out[e] = {"launches_ok": False, "branch": None, "totals": {k: 0 for k in TOTALS}}
    for r in doc.get("comparisons", []):
        c = out.get(_case(r))
        if c is not None:
            for k in TOTALS:
                c["totals"][k] += r[k]
    for key, c in out.items():
        errors = [e for e in doc["errors"] if e in (key, f"compare/{key}")]
        c["ok"] = _case_ok(key, c, errors)
    return out


def _verdict(doc: dict[str, Any]) -> bool:
    launches, t = doc["launches"], doc["totals"]
    if doc.get("sm100"):
        return (doc["gate"]["ok"] and not doc["errors"] and doc["selection"].get("ok") is True and doc["jit"].get("ok") is True
                and doc["bind"].get("ok") is True and {x["phase"] for x in launches} == {"linear", "weights"}
                and {x["branch"] for x in launches if x["phase"] == "linear"} == {"mxf8"}
                and all(_launch_ok(x) for x in launches) and _words_ok(t) and _weights_ok(t) and t["quant_rows"] > 0
                and t["reference_quant_rows"] > 0 and bool(doc["cases"]) and all(c["ok"] for c in doc["cases"].values()))
    return (doc["gate"]["ok"] and not doc["errors"] and doc["selection"].get("ok") is True and doc["mufu"].get("rcp_ok") is True
            and doc["schedule"].get("ok") is True
            and doc["jit"].get("ok") is True and doc["jit"].get("gemm_types") == ["GemmType::Batched", "GemmType::Normal"]
            and doc["bind"].get("ok") is True and {x["phase"] for x in launches} == {"linear", "weights", "einsum"}
            and {x["branch"] for x in launches if x["phase"] == "linear"} == ({"deepgemm"} if doc["batch_invariant"] else {"deepgemm", "flashinfer"})
            and all(_launch_ok(x) for x in launches) and _words_ok(t) and _weights_ok(t) and t["quant_rows"] > 0
            and t["reference_quant_rows"] > 0 and bool(doc["cases"]) and all(c["ok"] for c in doc["cases"].values()))


def _print_case(key: str, c: dict[str, Any]) -> None:
    t = c["totals"]
    print(f"[deepgemm] case {key:52s} {'GO' if c['ok'] else 'NO-GO':5s} launches_ok={c['launches_ok']} branch={c['branch']} "
          f"words={t['words']} !={t['mismatch']} unresolved={t['unresolved']} nonfinite={t['nonfinite_words']} quant={t['quant_rows']}"
          f"!={t['quant_mismatch']} ref={t['reference_coords']}+{t['reference_quant_rows']} twin!={t['twin_mismatch']} "
          f"nf_ref={t['nonfinite_reference']}!={t['nonfinite_mismatch']} blocks={t['weight_blocks']}!={t['weight_mismatch']} "
          f"band={t['band_blocks']}~{t['band_agree']}", flush=True)


def run(out: str, scratch: str | None, min_driver: int, want_cc: str, want_sms: int, workers: int, quick: bool, batch_invariant: bool,
        only: set[str]) -> dict[str, Any]:
    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory(dir=scratch)
    work = Path(tmp.name)
    env = environment(batch_invariant, work)
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config

    doc: dict[str, Any] = {"schema": SCHEMA, "argv": sys.argv, "env": env, "quick": quick, "batch_invariant": batch_invariant,
                           "phases": sorted(only), "environment": G._environment(), "gate": C.gate(min_driver, want_cc, want_sms),
                           "errors": {}}
    print(f"[deepgemm] gate {json.dumps(doc['gate'])}", flush=True)
    if not doc["gate"]["ok"]:
        (outdir / RECORD).write_text(json.dumps(seal_record(doc, False), indent=1) + "\n")
        print("DEEPGEMM GATE-FAIL", flush=True)
        raise SystemExit(3)
    sm100 = doc["sm100"] = int(doc["gate"]["torch_capability"].split(".")[0]) >= 10
    if sm100:
        only = only & {"linear"}
        doc["phases"] = sorted(only)
    doc["mufu"] = {"rcp_ok": None}
    if "mufu" in only:
        try:
            doc["mufu"] = C.mufu(work, "sm_" + doc["gate"]["torch_capability"].replace(".", ""))
            doc["mufu"]["rcp_ok"] = mufu_rcp_ok(doc["mufu"])
            for b in doc["mufu"]["builds"].values():
                if b.get("tables_kept"):
                    os.replace(b["tables_kept"], outdir / Path(b["tables_kept"]).name)
        except Exception as e:  # noqa: BLE001
            doc["errors"]["mufu"] = B._error(e)
    print(f"[deepgemm] mufu rcp_ok={doc['mufu'].get('rcp_ok')}", flush=True)
    cfg = VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))
    doc["selection"], doc["launches"], jobs = {}, [], []
    with set_current_vllm_config(cfg):
        try:
            doc["selection"] = selection_sm100(cfg) if sm100 else selection(cfg)
        except Exception as e:  # noqa: BLE001
            doc["errors"]["selection"] = B._error(e)
        print(f"[deepgemm] selection {json.dumps(doc['selection'], default=str)[:1500]}", flush=True)
        if "linear" in only:
            for i, (model, name, K, N) in enumerate(linear_cases()):
                if sm100 and model not in SM100_MODELS:
                    continue
                try:
                    with model_config(cfg, MODELS[model][2]):
                        if sm100:
                            launches, ljobs = linear_launches_sm100(work, model, name, K, N, QUICK_LINEAR_M if quick else SM100_LINEAR_M,
                                                                    7100 + i)
                        else:
                            Ms = QUICK_LINEAR_M if quick else sweep_for(K, N, doc["gate"]["sms"], batch_invariant)
                            launches, ljobs = linear_launches(work, model, name, K, N, Ms, 7100 + i, batch_invariant)
                    doc["launches"] += launches
                    jobs += ljobs
                    for x in launches[1:]:
                        print(f"[deepgemm] linear {model}/{name:28s} K={K:5d} N={N:5d} M={x['M']:4d} branch={x['branch']} "
                              f"det={x['deterministic']} operands={x['operands_ok']}", flush=True)
                except Exception as e:  # noqa: BLE001
                    doc["errors"][f"linear/{model}/{name}"] = B._error(e)
                    print(f"[deepgemm] linear {model}/{name} ERROR {doc['errors'][f'linear/{model}/{name}'][:400]}", flush=True)
        if "einsum" in only:
            try:
                with model_config(cfg, MODELS["dsv4"][2]):
                    launches, ejobs = einsum_launches(work, QUICK_EINSUM_M if quick else einsum_sweep(doc["gate"]["sms"]), 9100)
                doc["launches"] += launches
                jobs += ejobs
                for x in launches[1:]:
                    print(f"[deepgemm] einsum wo_a M={x['M']:4d} calls={x['calls']} det={x['deterministic']} "
                          f"operands={x['operands_ok']}", flush=True)
            except Exception as e:  # noqa: BLE001
                doc["errors"]["einsum/dsv4/wo_a"] = B._error(e)
                print(f"[deepgemm] einsum ERROR {doc['errors']['einsum/dsv4/wo_a'][:400]}", flush=True)
    if sm100:
        doc["schedule"] = {"not_run": "sm_100's launch configurations are not predicted", "predicted": [], "ok": None}
        doc["jit"] = jit_sm100(Path(env["DG_JIT_CACHE_DIR"]))
    else:
        try:
            doc["schedule"] = schedule(doc["launches"], doc["gate"]["sms"])
        except Exception as e:  # noqa: BLE001
            doc["errors"]["schedule"] = B._error(e)
            doc["schedule"] = {"predicted": [], "ok": False}
        print(f"[deepgemm] schedule configs={len(doc['schedule'].get('configs', {}))} "
              f"predicted={len(doc['schedule']['predicted'])} ok={doc['schedule']['ok']}", flush=True)
        doc["jit"] = jit(Path(env["DG_JIT_CACHE_DIR"]), doc["schedule"]["predicted"])
    print(f"[deepgemm] jit files={doc['jit']['files']} gemms={doc['jit']['gemms']} layouts={doc['jit']['layouts']} "
          f"types={doc['jit']['gemm_types']} unlaunched={len(doc['jit']['unlaunched'])} ok={doc['jit']['ok']}", flush=True)
    try:
        doc["bind"] = bind_check_sm100() if sm100 else bind_check()
    except Exception as e:  # noqa: BLE001
        doc["errors"]["bind"] = B._error(e)
        doc["bind"] = {"ok": False}
    print(f"[deepgemm] bind ok={doc['bind']['ok']}; comparing {len(jobs)} jobs on {workers} workers", flush=True)
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for res in ex.map(compare, jobs):
            key = _case(res) if res["phase"] == "weights" or res.get("M") is not None else f"{res['phase']}/{res['model']}/{res['case']}"
            if "error" in res:
                doc["errors"][f"compare/{key}"] = res["error"]
                continue
            agg = results.setdefault(key, {"phase": res["phase"], "model": res["model"], "case": res["case"], "M": res.get("M"),
                                           **{k: 0 for k in TOTALS}, "first_mismatch": None})
            for k in TOTALS:
                agg[k] += res[k]
            agg["first_mismatch"] = agg["first_mismatch"] or res["first_mismatch"]
    doc["comparisons"] = list(results.values())
    doc["totals"] = {k: sum(r[k] for r in doc["comparisons"]) for k in TOTALS}
    doc["cases"] = cases(doc)
    for key, c in doc["cases"].items():
        _print_case(key, c)
    doc = seal_record(doc, _verdict(doc))
    (outdir / RECORD).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.cleanup()
    print(f"DEEPGEMM {'GO' if doc['ok'] else 'NO-GO'} {doc['digest']} totals={json.dumps(doc['totals'])} "
          f"no-go cases={[k for k, c in doc['cases'].items() if not c['ok']]} errors={sorted(doc['errors'])}", flush=True)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DeepGEMM's and FlashInfer's sm_90 block-FP8 linears and the wo_a einsum against their Programs")
    ap.add_argument("--out", required=True, help=f"directory for {RECORD}")
    ap.add_argument("--scratch", default=None, help="parent of the scratch directory (operands, JIT caches); default the system temp")
    ap.add_argument("--min-driver", type=int, default=575)
    ap.add_argument("--want-cc", default="9.0")
    ap.add_argument("--want-sms", type=int, default=132)
    ap.add_argument("--workers", type=int, default=C.cpu_workers())
    ap.add_argument("--quick", action="store_true", help=f"linear M in {QUICK_LINEAR_M}, einsum M in {QUICK_EINSUM_M}: a first signal")
    ap.add_argument("--batch-invariant", action="store_true", help="VLLM_BATCH_INVARIANT=1: every M takes DeepGEMM's branch")
    ap.add_argument("--only", default=",".join(PHASES), help=f"comma list of phases: {', '.join(PHASES)} (a GO needs all three)")
    a = ap.parse_args(argv)
    doc = run(a.out, a.scratch, a.min_driver, a.want_cc, a.want_sms, a.workers, a.quick, a.batch_invariant, set(a.only.split(",")))
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
