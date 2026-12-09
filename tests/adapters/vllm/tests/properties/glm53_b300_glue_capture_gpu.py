"""GLM-5.3's glue on a B300 (cc 10.3) at vLLM d9105ea80, word for word against its Definitions: the kernels between the captured
GEMMs, attention and norms that the served TP8 FP8 configuration launches.

One GPU process writes `<out>/glm53_b300_glue_capture.json`, the property record `glm53_b300_glue_capture`
(`records.property_record`), and the SASS it reads under `<out>/sass/`:

  gate      `fa2_target_capture_gpu.gate`: driver, cc 10.3, 148 SMs; nothing else runs when it fails (exit 3).
  residual  the shared and routed experts' sum (`DefaultMoERunner.forward`, fused_moe/runner/moe_runner.py:780), which Inductor
            compiles into the layer's graph: ``a + b`` compiled as the served graph compiles it, and eager, over every bf16 word a
            against RESIDUAL_B, each against `Bf16AddRow_v1` (F2FP's NaN 0x7FFF) and the H200's `ResidualAdd_v1` (aten's 0x7FC0);
            the compiled kernel's PTX and SASS from Triton's cache.
  q_quant   `_DecodeConcatQuantFP8` (mla_attention.py:1464-1494, built at :682, called at :1013) under the custom ops the FP8
            checkpoint gets (``none`` and ``+quant_fp8``, config/vllm.py:1435-1462): the forward `CustomOp` dispatches (it is
            registered as ``mla_decode_concat_quant_fp8``, so ``none`` disables it and its `forward_native` is compiled), and its
            words on Q_TOKENS tokens of 8 heads x (512 + 64) holding every bf16 word, at each of SCALES, against
            `Fp8StaticQuantRow_v1`; the compiled kernel's PTX and SASS.
  dequant   `gather_and_maybe_dequant_cache` under ``fp8`` (sparse_mla_attention.py:750) over a cache of every byte, three
            requests with chunk starts inside a block and across blocks, at each of SCALES: each request's context rows against
            `Fp8KvDequantRow_v1` of cache row ``block_table[req, p // 64]`` at position p, and the workspace rows past them
            untouched; the 576-entry fp8 instantiation's SASS.
  index     `triton_convert_req_index_to_global_index` as the sparse FlashInfer MLA backend calls it (flashinfer_mla_sparse.py:418,
            top-k width 2048, ``return_valid_counts``) at block strides 64 and 72: every row's slots and count against
            `index_rows`, the valid slots compacted to the front in column order and -1 after.
  lm_head   the shard's projection, `F.linear` (`dispatch_unquantized_gemm`'s default, layers/utils.py:92-98) at K 6144 and
            N 19360 (vocabulary 154880 over TP 8): `acquire.served.probe_routes` at each M of LM_M, and at each M of LM_WORDS rows 0
            and M - 1 of `F.linear`'s words on LM_COLS against the probed route's `cublas_route_rows`.  The logits' all-gather
            (`LogitsProcessor._gather_logits`, `tensor_model_parallel_all_gather` on the last dimension) is a copy in rank
            order, read from source, not launched.

GO = the gate, every residual word of the compiled add equal to `Bf16AddRow_v1` with its kernel's add unfused (FADD or
HADD2, no FFMA) and no FTZ form, the compiled ``forward_native`` dispatched with every q_quant byte exact, its reciprocal one
``div.full.f32`` and no FFMA or FTZ form in its kernel, every dequant word exact with the rest of the workspace untouched and its SASS's product unfused, every
index row and count exact, and every lm_head M probed to one route with its compared words exact.

    cd tests/adapters/vllm; PYTHONPATH=$PWD:$TREE/adapters/vllm:$TREE
    $PY tests/properties/glm53_b300_glue_capture_gpu.py --out DIR --scratch /tmp
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from tests.properties import fa2_target_capture_gpu as C
from tests.properties import glm53_cuda_rmsnorm_capture_gpu as R
from verity_vllm.engine.env import served_defaults
from verity_vllm.records.property_record import REGISTRY
from verity_vllm.records.property_record import seal as seal_record

SCHEMA = REGISTRY["glm53_b300_glue_capture"].schema
RECORD = "glm53_b300_glue_capture.json"
SEED = 5304
#: b operands of the residual add: zeros, ones, infinities, NaNs, subnormals, the largest finite, then random words
RESIDUAL_B = (0x0000, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC0, 0xFFA1, 0x0001, 0x8001, 0x7F7F, 0xFF7F, 0x0080, 0x4B00,
              0x3B80, 0xC780)
RESIDUAL_RANDOM = 48
#: scale words of the static quantisation and the read-back: the served 1.0, inexact reciprocals, one past 448, a tiny one
SCALES = (0x3F800000, 0x3F500000, 0x40400000, 0x43000000, 0x0D800000)
Q_TOKENS = 16
HEADS, NOPE, ROPE = 8, 512, 64
BLOCK, ENTRY = 64, 576
#: per request: (context tokens, chunk start)
DEQUANT_REQUESTS = ((70, 0), (1, 5), (130, 64), (63, 129))
TOPK = 2048
INDEX_TOKENS = 9
LM_K, LM_N = 6144, 154880 // 8
LM_M = (*range(1, 65), 96, 128, 192, 256, 384, 512, 768, 1024)
LM_WORDS = (1, 6, 12, 48, 256)
LM_COLS = np.r_[0:1024, LM_N - 1024:LM_N]
#: the mangled name of the 576-entry fp8 (kFp8E4M3 = 1) bf16 gather
DEQUANT_KERNEL = r"(?i)gather_and_maybe_dequant_cache_page.*bfloat16.*Fp8KVCacheDataTypeE1ELi576E"


def _u16(t) -> np.ndarray:
    return t.contiguous().cpu().view(__import__("torch").int16).numpy().view(np.uint16)


def _bf16_tensor(words: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(words).view(np.int16)).view(torch.bfloat16).cuda()


def _f32_scalar(word: int):
    import torch

    return torch.from_numpy(np.array([word], np.uint32).view(np.float32)).cuda()


def _mismatch(got: np.ndarray, want: np.ndarray) -> dict[str, Any]:
    bad = np.flatnonzero(np.asarray(got).ravel() != np.asarray(want).ravel())
    return {"mismatch": int(bad.size), "first": [[int(i), int(np.asarray(got).ravel()[i]), int(np.asarray(want).ravel()[i])]
                                                for i in bad[:8]]}


# ----------------------------------------------------------------------------------------------------------------- residual
def residual_operands(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """a (B, 65536): every bf16 word in each row; b (B, 65536): each row one word of RESIDUAL_B and RESIDUAL_RANDOM random ones."""
    rng = np.random.default_rng(seed)
    bs = np.array(RESIDUAL_B + tuple(rng.integers(0, 1 << 16, RESIDUAL_RANDOM)), np.uint16)
    a = np.tile(np.arange(1 << 16, dtype=np.uint16), (len(bs), 1))
    return a, np.repeat(bs[:, None], 1 << 16, axis=1)


def residual_models(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """`Bf16AddRow_v1` (F2FP: NaN 0x7FFF) and the H200's `ResidualAdd_v1` (aten: NaN 0x7FC0) on every element."""
    from verity.circuits.kernels import tc as K

    with np.errstate(all="ignore"):
        s = (K.bf16_to_f32_batch(a)[0].view(np.float32) + K.bf16_to_f32_batch(b)[0].view(np.float32)).astype(np.float32)
    u = s.view(np.uint32)
    return {"Bf16AddRow_v1": K.f2fp_bf16_batch(u)[0], "ResidualAdd_v1": K.f32_to_bf16_rn_batch(u)[0]}


PTX_OPS = ("add.f32", "add.rn.f32", "mul.f32", "mul.rn.f32", "fma.rn.f32", "div.full.f32", "div.rn.f32", "div.approx.f32",
           "rcp.rn.f32", "rcp.approx.ftz.f32", "min.f32", "max.f32", "min.NaN.f32", "max.NaN.f32", "cvt.rn.bf16.f32",
           "cvt.rn.bf16x2.f32", "cvt.rn.satfinite.e4m3x2.f32", "add.rn.bf16", "add.rn.bf16x2", "ftz")


def sass_ops(text: str) -> dict[str, int]:
    """Every opcode with its modifiers in a SASS listing, counted."""
    import collections
    import re

    return dict(sorted(collections.Counter(m.group(1) for m in re.finditer(
        r"^\s+/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", text, re.M)).items()))


def triton_kernels(cache: Path, before: set[Path], keep: str, out: Path) -> dict[str, Any]:
    """Each kernel Triton compiled into `cache` since `before` whose name holds `keep`: its PTX's counts of PTX_OPS and its
    SASS's opcodes, both listings written under `out`."""
    import shutil
    import subprocess

    cuobjdump = shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump")
    out.mkdir(parents=True, exist_ok=True)
    found: dict[str, Any] = {}
    for cubin in sorted(set(cache.rglob("*.cubin")) - before):
        if keep not in cubin.name:
            continue
        text = subprocess.run([cuobjdump, "-sass", str(cubin)], capture_output=True, text=True).stdout
        (out / f"{cubin.stem}.sass").write_text(text)
        rec: dict[str, Any] = {"sass": sass_ops(text)}
        ptx = cubin.with_suffix(".ptx")
        if ptx.exists():
            (out / ptx.name).write_text(ptx.read_text())
            body = ptx.read_text()
            rec["ptx"] = {op: body.count(op) for op in PTX_OPS}
        found[cubin.stem] = rec
    return found


def _count(ops: dict[str, int], head: str) -> int:
    return sum(v for k, v in ops.items() if k.split(".")[0] == head)


def residual_phase(torch: Any, sass_dir: Path, triton_cache: Path) -> dict[str, Any]:
    a, b = residual_operands()
    models = residual_models(a, b)
    ta, tb = _bf16_tensor(a), _bf16_tensor(b)
    before = set(triton_cache.rglob("*.cubin"))
    compiled = torch.compile(lambda x, y: x + y, dynamic=False, fullgraph=True)
    got = {"compiled": _u16(compiled(ta, tb)), "eager": _u16(ta + tb)}
    again = _u16(compiled(ta, tb))
    rec: dict[str, Any] = {"elements": int(a.size), "b_words": [int(v) for v in b[:, 0]],
                           "deterministic": bool(np.array_equal(again, got["compiled"])), "words": {}}
    for path, words in got.items():
        rec["words"][path] = {name: _mismatch(words, want) for name, want in models.items()}
    sample = np.random.default_rng(SEED).choice(a.size, 2048, replace=False)
    from verity.circuits.ops.rows import add_row

    rec["reference_sample_agrees"] = add_row(a.ravel()[sample].tolist(), b.ravel()[sample].tolist()) == \
        models["Bf16AddRow_v1"].ravel()[sample].tolist()
    rec["kernels"] = triton_kernels(triton_cache, before, "add", sass_dir / "residual")
    s = [k["sass"] for k in rec["kernels"].values()]
    # an f32 add then RN to bf16 is the correctly rounded bf16 add (24 >= 2 * 8 + 2 bits), so ptxas may emit either form
    rec["sass_ok"] = bool(s) and all(_count(v, "FFMA") == 0 and not any("FTZ" in k for k in v)
                                     and (_count(v, "FADD") > 0 or _count(v, "HADD2") > 0) for v in s)
    rec["ok"] = (rec["deterministic"] and rec["reference_sample_agrees"] and rec["sass_ok"]
                 and rec["words"]["compiled"]["Bf16AddRow_v1"]["mismatch"] == 0)
    return rec


# ------------------------------------------------------------------------------------------------------------------ q_quant
def q_operands(seed: int = SEED) -> np.ndarray:
    """(Q_TOKENS, HEADS, NOPE + ROPE) bf16 words: every bf16 word once, the rest random, in a seeded order."""
    rng = np.random.default_rng(seed)
    n = Q_TOKENS * HEADS * (NOPE + ROPE)
    words = np.concatenate([np.arange(1 << 16, dtype=np.uint16), rng.integers(0, 1 << 16, n - (1 << 16)).astype(np.uint16)])
    return rng.permutation(words).reshape(Q_TOKENS, HEADS, NOPE + ROPE)


def q_quant_op(torch: Any) -> tuple[Any, dict[str, Any]]:
    """`_DecodeConcatQuantFP8` as the attention layer builds it, under the custom ops VllmConfig gives the FP8 checkpoint: the
    forward `CustomOp` dispatched (`forward_cuda` or `forward_native`) and whether it is compiled."""
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor.layers.attention.mla_attention import _DecodeConcatQuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    cfg = VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE, custom_ops=["none", "+quant_fp8"]))
    with set_current_vllm_config(cfg):
        op = _DecodeConcatQuantFP8(static=True, group_shape=GroupShape.PER_TENSOR, compile_native=True)
        enabled = bool(op.enabled())
    fm = op._forward_method
    # `dispatch_forward` returns the bound `forward_cuda` when the op is enabled, else `forward_native` through `maybe_compile`
    plain = next((n for n in ("forward_cuda", "forward_native") if fm == getattr(op, n)), None)
    which = plain or ("forward_native" if not enabled else repr(fm)[:200])
    return op, {"name": type(op).name, "custom_ops": list(cfg.compilation_config.custom_ops), "enabled": enabled,
                "forward": which, "compiled": plain is None and not enabled}


def q_quant_phase(torch: Any, sass_dir: Path, triton_cache: Path) -> dict[str, Any]:
    from verity_vllm.definitions.registry import fp8_static as F

    before = set(triton_cache.rglob("*.cubin"))
    op, dispatch = q_quant_op(torch)
    x = q_operands()
    # the layer's operands: ql_nope a transposed (heads-major) view, as `forward_mqa` hands it over
    nope = _bf16_tensor(np.ascontiguousarray(x[:, :, :NOPE].transpose(1, 0, 2))).transpose(0, 1)
    pe = _bf16_tensor(x[:, :, NOPE:])
    rec: dict[str, Any] = {"dispatch": dispatch, "tokens": Q_TOKENS, "scales": {}}
    for s in SCALES:
        got = op(nope, pe, _f32_scalar(s)).contiguous().view(torch.uint8).cpu().numpy()
        want = F.quant_rows(x.reshape(Q_TOKENS, -1), s)[0].reshape(x.shape)
        again = op(nope, pe, _f32_scalar(s)).contiguous().view(torch.uint8).cpu().numpy()
        rec["scales"][hex(s)] = {**_mismatch(got, want), "deterministic": bool(np.array_equal(got, again))}
    rec["kernels"] = triton_kernels(triton_cache, before, "", sass_dir / "q_quant")
    s = [k["sass"] for k in rec["kernels"].values()]
    # the Definition's reciprocal is `div.full.f32` (DivFullScaleA, DivFullRcp), as Triton lowers `scale.reciprocal()`
    rec["sass_ok"] = bool(s) and all(_count(v, "FFMA") == 0 and not any("FTZ" in k for k in v) for v in s) and all(
        k["ptx"]["div.full.f32"] == 1 and k["ptx"]["div.rn.f32"] == 0 for n, k in rec["kernels"].items() if "reciprocal" in n)
    rec["ok"] = (dispatch["forward"] == "forward_native" and dispatch["compiled"] and rec["sass_ok"]
                 and any("reciprocal" in k for k in rec["kernels"])
                 and all(v["mismatch"] == 0 and v["deterministic"] for v in rec["scales"].values()))
    return rec


# ------------------------------------------------------------------------------------------------------------------ dequant
def dequant_operands(seed: int = SEED) -> dict[str, np.ndarray]:
    """A cache of every byte (blocks of BLOCK rows of ENTRY bytes), each request's block table row (distinct physical blocks),
    the output starts and the chunk starts."""
    rng = np.random.default_rng(seed)
    need = [-(-(start + n) // BLOCK) for n, start in DEQUANT_REQUESTS]
    blocks = sum(need) + 3
    cache = rng.permutation(np.resize(np.arange(256, dtype=np.uint8), blocks * BLOCK * ENTRY)).reshape(blocks, BLOCK, ENTRY)
    width = max(need)
    phys = rng.permutation(blocks).astype(np.int32)
    table: np.ndarray = np.full((len(DEQUANT_REQUESTS), width), -7, np.int32)
    at = 0
    for r, n in enumerate(need):
        table[r, :n] = phys[at:at + n]
        at += n
    cu = np.concatenate([[0], np.cumsum([n for n, _ in DEQUANT_REQUESTS])]).astype(np.int32)
    return {"cache": cache, "block_table": table, "cu_seq_lens": cu,
            "seq_starts": np.array([s for _, s in DEQUANT_REQUESTS], np.int32)}


def dequant_rows_at(ops: dict[str, np.ndarray], scale: int) -> np.ndarray:
    """The rows the gather writes: output row cu[r] + i is `Fp8KvDequantRow_v1` of cache row block_table[r, p // BLOCK], p % BLOCK
    at p = seq_starts[r] + i."""
    from verity_vllm.definitions.registry import fp8_static as F

    rows = []
    for r, (n, start) in enumerate(DEQUANT_REQUESTS):
        for i in range(n):
            p = start + i
            rows.append(ops["cache"][ops["block_table"][r, p // BLOCK], p % BLOCK])
    return F.dequant_rows(np.stack(rows), scale)[0]


def dequant_phase(torch: Any, sass_dir: Path) -> dict[str, Any]:
    from vllm import _custom_ops as ops

    o = dequant_operands()
    n = int(o["cu_seq_lens"][-1])
    cache = torch.from_numpy(o["cache"]).cuda()
    table, cu, starts = (torch.from_numpy(o[k]).cuda() for k in ("block_table", "cu_seq_lens", "seq_starts"))
    token_to_seq = torch.zeros(n, dtype=torch.int32, device="cuda")
    rec: dict[str, Any] = {"tokens": n, "requests": [list(r) for r in DEQUANT_REQUESTS], "scales": {}}
    fill = 0x5A5A
    for s in SCALES:
        dst = _bf16_tensor(np.full((n + 32, ENTRY), fill, np.uint16))
        ops.gather_and_maybe_dequant_cache(src_cache=cache, dst=dst, block_table=table, cu_seq_lens=cu,
                                           token_to_seq=token_to_seq, num_tokens=n, kv_cache_dtype="fp8",
                                           scale=_f32_scalar(s), seq_starts=starts)
        got = _u16(dst)
        rec["scales"][hex(s)] = {**_mismatch(got[:n], dequant_rows_at(o, s)),
                                 "untouched_past": bool((got[n:] == fill).all())}
    lib, found = R.library_sass("_C_stable_libtorch.abi3.so", "10.3",
                                DEQUANT_KERNEL,
                                sass_dir / "dequant")
    (sass_dir / "dequant.sass").write_text("".join(found.values()))
    lib["functions"] = {k: R.op_counts(v, ("FMUL", "FFMA", "F2FP", "HADD2")) for k, v in found.items()}
    rec["sass"] = lib
    rec["sass_ok"] = bool(lib["functions"]) and all(v["FMUL"] > 0 and v["FFMA"] == 0 and v["ftz"] == 0
                                                     for v in lib["functions"].values())
    rec["ok"] = rec["sass_ok"] and all(v["mismatch"] == 0 and v["untouched_past"] for v in rec["scales"].values())
    return rec


# -------------------------------------------------------------------------------------------------------------------- index
def index_operands(seed: int = SEED) -> dict[str, np.ndarray]:
    """INDEX_TOKENS rows of TOPK token indices over three requests: valid positions, -1 holes, other negatives, positions past
    the table, a row of all -1 and a row all valid."""
    rng = np.random.default_rng(seed)
    width = 40
    table = rng.choice(5000, (3, width), replace=False).astype(np.int32)
    req = np.array([0, 0, 1, 2, 2, 2, 1, 0, 2], np.int32)[:INDEX_TOKENS]
    tok = rng.integers(0, width * BLOCK, (INDEX_TOKENS, TOPK)).astype(np.int32)
    holes = rng.random((INDEX_TOKENS, TOPK))
    tok[holes < 0.2] = -1
    tok[(holes >= 0.2) & (holes < 0.23)] = -5
    tok[(holes >= 0.23) & (holes < 0.26)] = width * BLOCK + rng.integers(0, 4000)
    tok[3] = -1
    tok[4] = rng.permutation(width * BLOCK)[:TOPK]
    return {"req_id": req, "block_table": table, "token_indices": tok}


def index_rows(o: dict[str, np.ndarray], stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's valid slots ``block_table[req, t // BLOCK] * stride + t % BLOCK`` in column order, then -1; and its count.  A
    token t is valid when t >= 0 and t // BLOCK is inside the table."""
    width = o["block_table"].shape[1]
    out = np.full(o["token_indices"].shape, -1, np.int32)
    counts: np.ndarray = np.zeros(len(out), np.int32)
    for r, (req, row) in enumerate(zip(o["req_id"], o["token_indices"])):
        valid = row[(row >= 0) & (row // BLOCK < width)]
        slots = o["block_table"][req, valid // BLOCK] * stride + valid % BLOCK
        out[r, :len(slots)] = slots
        counts[r] = len(slots)
    return out, counts


def index_phase(torch: Any) -> dict[str, Any]:
    from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index

    o = index_operands()
    t = {k: torch.from_numpy(v).cuda() for k, v in o.items()}
    rec: dict[str, Any] = {"tokens": INDEX_TOKENS, "topk": TOPK, "strides": {}}
    for stride in (BLOCK, 72):
        got, counts = triton_convert_req_index_to_global_index(t["req_id"], t["block_table"], t["token_indices"], BLOCK_SIZE=BLOCK,
                                                                BLOCK_STRIDE_ROWS=stride, NUM_TOPK_TOKENS=TOPK,
                                                                return_valid_counts=True)
        want, want_counts = index_rows(o, stride)
        rec["strides"][str(stride)] = {**_mismatch(got.cpu().numpy(), want),
                                       "count_mismatch": int(np.count_nonzero(counts.cpu().numpy() != want_counts)),
                                       "counts": counts.cpu().numpy().tolist()}
    rec["ok"] = all(v["mismatch"] == 0 and v["count_mismatch"] == 0 for v in rec["strides"].values())
    return rec


# ------------------------------------------------------------------------------------------------------------------ lm_head
def lm_weights(seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((LM_N, LM_K), dtype=np.float32) * np.float32(2 ** -6)
    return (f.view(np.uint32) >> 16).astype(np.uint16)


def lm_rows(m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((m, LM_K), dtype=np.float32) * np.exp2(rng.integers(-3, 4, (m, LM_K))).astype(np.float32)
    return (f.view(np.uint32) >> 16).astype(np.uint16)


def lm_head_phase(torch: Any) -> dict[str, Any]:
    from vllm.model_executor.layers.utils import default_unquantized_gemm, dispatch_unquantized_gemm
    from verity_vllm.acquire import served as SV
    from verity_vllm.definitions.registry import bf16_gemm_check as BC

    rec: dict[str, Any] = {"dispatch": dispatch_unquantized_gemm().__name__, "routes": {}, "words": {}, "errors": {}}
    for m in LM_M:
        try:
            rec["routes"][str(m)] = SV.probe_routes([[m, LM_K, LM_N]])["routes"][f"{m},{LM_K},{LM_N}"]
        except ValueError as e:
            rec["errors"][f"route/M{m}"] = f"{type(e).__name__}: {e}"[:600]
    w = lm_weights()
    tw = _bf16_tensor(w)
    for m in LM_WORDS:
        route = rec["routes"].get(str(m))
        if route is None:
            continue
        x = lm_rows(m, SEED + m)
        y = _u16(torch.nn.functional.linear(_bf16_tensor(x), tw))
        rows = sorted({0, m - 1})
        want = BC.cublas_route_rows(route, x[rows], w[LM_COLS])
        rec["words"][str(m)] = {**_mismatch(y[rows][:, LM_COLS], want), "route": route,
                                "linear_mismatch": int(np.count_nonzero(BC.linear_rows(x[rows], w[LM_COLS]) != y[rows][:, LM_COLS]))}
    rec["ok"] = (rec["dispatch"] == default_unquantized_gemm.__name__ and len(rec["routes"]) == len(LM_M)
                 and len(rec["words"]) == len(LM_WORDS) and all(v["mismatch"] == 0 for v in rec["words"].values()))
    return rec


# ---------------------------------------------------------------------------------------------------------------------- main
PHASES = ("residual", "q_quant", "dequant", "index", "lm_head")
#: what a phase may raise and the record keeps beside the others' results
PHASE_ERRORS = (RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError, OSError, AssertionError)


def _verdict(doc: dict[str, Any]) -> bool:
    return bool(doc.get("gate", {}).get("ok") and all(doc.get(p, {}).get("ok") for p in PHASES) and not doc.get("errors"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--want-cc", default="10.3")
    ap.add_argument("--want-sms", type=int, default=148)
    ap.add_argument("--min-driver", type=int, default=575)
    ap.add_argument("--phases", default=",".join(PHASES))
    a = ap.parse_args(argv)
    out = Path(a.out)
    sass_dir = out / "sass"
    sass_dir.mkdir(parents=True, exist_ok=True)
    cleared = served_defaults()
    scratch = Path(a.scratch or "/tmp") / f"glue-{os.getpid()}"
    triton_cache = scratch / "triton"
    os.environ.update({"TRITON_CACHE_DIR": str(triton_cache), "TORCHINDUCTOR_CACHE_DIR": str(scratch / "inductor")})
    gate = C.gate(a.min_driver, a.want_cc, a.want_sms)
    if not gate["ok"]:
        print(f"GLM53-B300-GLUE GATE-FAIL {gate}")
        return 3
    import torch

    doc: dict[str, Any] = {"schema": SCHEMA, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": sys.argv,
                           "gate": gate, "env_cleared": cleared, "versions": {"torch": torch.__version__}, "errors": {}}
    runs = {"residual": lambda: residual_phase(torch, sass_dir, triton_cache), "q_quant": lambda: q_quant_phase(torch, sass_dir, triton_cache),
            "dequant": lambda: dequant_phase(torch, sass_dir), "index": lambda: index_phase(torch),
            "lm_head": lambda: lm_head_phase(torch)}
    for phase in a.phases.split(","):
        try:
            doc[phase] = runs[phase]()
            print(f"[glue] {phase} ok={doc[phase]['ok']}", flush=True)
        except PHASE_ERRORS as e:
            doc["errors"][phase] = f"{type(e).__name__}: {e}"[:2000]
            print(f"[glue] {phase}: {doc['errors'][phase]}", file=sys.stderr, flush=True)
    sealed = seal_record(doc, _verdict(doc))
    (out / RECORD).write_text(json.dumps(sealed, indent=1, default=str) + "\n")
    print(f"GLM53-B300-GLUE {'GO' if sealed['ok'] else 'NO-GO'} "
          + " ".join(f"{p}={doc.get(p, {}).get('ok')}" for p in PHASES) + f" errors={len(doc['errors'])} digest={sealed['digest']}")
    return 0 if sealed["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
