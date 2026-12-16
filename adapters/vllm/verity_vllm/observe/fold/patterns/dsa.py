"""GLM-5.3's cc 9.0 DSA observer folds.

The patterns in this module are deliberately the recorded vLLM d9105ea80,
cc 9.0 specialisations.  They turn the two Triton fusion kernels, DeepGEMM's
unobserved MQA launch, the short-row top-k and FA3 sparse MLA into the same
Definitions used by the export frontend; over an FP8 KV cache (`fp8_ds_mla`,
`--kv-cache-dtype fp8`) the fused norm/RoPE launch's cache row and the
128-column request-index conversion, with `dsa_flashmla`'s q concat and
FlashMLA sparse fp8 decode in FA3's place.  Which cache a launch serves is read
from its constexprs and pointers alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from verity.circuits.defs import bind

from verity_vllm.definitions.registry import dsa, dsa_topk_mask
from verity_vllm.definitions.registry.boolean_rope import RoPEHeadGptJV2
from verity_vllm.definitions.registry.dsa_norm import DsaRMSNorm
from verity_vllm.definitions.registry.sparse_mla import SPARSE_MLA_GLM53
from verity_vllm.definitions.registry.sparse_mla_split import (
    SparseMlaSplit,
    launch_num_splits,
)
from verity_vllm.observe.events import TritonLaunch, ViewDesc
from verity_vllm.observe.fold.patterns import draft
from verity_vllm.observe.fold.patterns.collectives import TpFusedAllReduceRmsNorm
from verity_vllm.observe.fold.patterns.cublas import CublasLinear, MlaAbsorbBmm
from verity_vllm.observe.fold.patterns.dsa_cache import (
    DsMlaCache,
    _ds_mla_cache,
    _indexer_launches,
    _module,
    _module_state,
    _root,
    _slots,
    _state,
    mqa_rows,
    record_sms,
)
from verity_vllm.observe.fold.patterns.dsa_decode_quant import DsaDecodeConcatQuant
from verity_vllm.observe.fold.patterns.dsa_dense import DsaDensePrefill
from verity_vllm.observe.fold.patterns.dsa_masked import DsaMaskedPrefill
from verity_vllm.observe.fold.patterns.dsa_flashmla import DsaConcatQ, DsaFlashMlaDecode
from verity_vllm.observe.fold.patterns.dsa_trtllm import DsaQCuteDsl, DsaTrtllmSparseMla
from verity_vllm.observe.fold.patterns.embedding import (
    FusedEhNorm,
    FusedEmbedEhNorm,
    FusedEmbedNorm,
)
from verity_vllm.observe.fold.patterns.fp8 import (
    DeepGemmMxf8Gemm,
    DynamicDeepGemmFp8Linear,
    PackedFp8GroupQuant,
)
from verity_vllm.observe.fold.patterns.geometry import (
    GeometryError,
    is_row_major,
    sub_rows,
)
from verity_vllm.observe.fold.patterns.kv_cache import kv_slot_rows
from verity_vllm.observe.fold.patterns.norms import CudaFusedAddRmsNorm, CudaRmsNorm
from verity_vllm.observe.fold.patterns.ops import (
    as_float,
    bound_args,
    op_name,
    op_parts,
    triton_name,
)
from verity_vllm.observe.fold.patterns.resolutions import unsupported
from verity_vllm.observe.fold.patterns.rotary import step_positions
from verity_vllm.observe.fold.patterns.target import _targets, target_of, vocab_kind
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    Gather,
    GatherMany,
    Group,
    PerRow,
    Pieces,
    Resolution,
    Shared,
    StepContext,
    Transparent,
    Unsupported,
    scratch_rows,
    scratch_view,
)
from verity_vllm.observe.fold.tree import TreeNode
from verity_vllm.program.frontend.rules.vllm_dsa import (
    MAX_LOGITS,
    PAD_SCORE,
    long_row_keys,
)
from verity_vllm.program.frontend.rules.vllm_dsa_fp8 import DS_MLA_TILE

NORM_KERNEL = "_fused_norm_rope_kernel"
Q_KERNEL = "_fused_q_kernel"
MQA_STAGE = "cp_gather_indexer_k_quant_cache"
TOPK_PREFILL = "top_k_per_row_prefill"
TOPK_DECODE = "cooperative_topk"
#: cc 10.x's decode top-k (`sparse_attn_indexer.py:643-655`): (logits, lengths, output, workspace, k, width), positional
TOPK_PERSISTENT = "persistent_topk"
#: the namespace of the DSA top-k plugin's canonical selectors (`benchmarks/dsa_topk`, ``canonical-ext``), which write a row past
#: TOPK keys as its top-TOPK set in ascending index order
CANONICAL_TOPK_NS = "verity_dsa_topk"
INDEX_SHARE_KERNEL = "vllm.v1.attention.backends.mla.sparse_utils.ConvertReqIndexToGlobalIndexKernel.kernel"
FA3_OP = "fwd"
NORM_SRC_SHA = "2dcf56892eb2b61c0f0249965013fc1f63968c00e473b3df35cb186d42c650de"
Q_SRC_SHA = "7380a1385db787ceded52869fe395160e859d22710ca46f20d1d0fdef2f41043"
INDEX_SHARE_SRC_SHA = "ad40bdb415664d3b65e3e4163863158096f2ea52f2e2a3e01ff8be63aeb98f63"


def _one_row(v: ViewDesc, row: int, shape: tuple[int, ...] | None = None) -> ViewDesc:
    """A one-row physical view retaining ``v``'s row stride."""
    if v.rank < 1 or not 0 <= row < v.shape[0]:
        raise GeometryError(f"row {row} outside {v!r}")
    return ViewDesc(v.alloc, v.offset + row * v.strides[0], shape or (1, *v.shape[1:]), (v.strides[0], *v.strides[1:]), v.dtype, v.device)


def _slot_rows(v: ViewDesc, width: int) -> ViewDesc:
    """Flatten ``[blocks, block, physical-width]`` to logical slot rows."""
    if v.rank != 3 or v.shape[2] < width or v.strides[1:] != (v.shape[2], 1):
        raise GeometryError(f"cache is not [blocks, block, physical-width] row-major: {v!r}")
    return ViewDesc(v.alloc, v.offset, (v.shape[0] * v.shape[1], width), (v.strides[1], 1), v.dtype, v.device)


@dataclass(frozen=True)
class IndexCache:
    """The index-K cache as `_fp8_quant_and_cache_write` lays it out (vLLM d9105ea80 deepseek_v32/common/kernels.py:63-87): block b of
    the [blocks, BS, W] byte cache holds its BS slots' D e4m3 bytes one row after another, then their BS f32 scales, so slot s =
    BS b + o has its row at byte BS W b + D o and its scale at byte BS W b + BS D + 4 o.  ``rows`` is the cache as [blocks R, D] bytes
    (R = BS W / D rows a block, the last R - BS of them the scales' bytes) and ``scales`` the f32 words from block 0's first scale;
    `row` and `scale` are slot s's index in each."""

    rows: ViewDesc
    scales: ViewDesc
    BS: int
    R: int
    SW: int

    def row(self, s: int) -> int:
        return self.R * (s // self.BS) + s % self.BS

    def scale(self, s: int) -> int:
        return self.SW * (s // self.BS) + s % self.BS

    @property
    def slots(self) -> int:
        return self.rows.shape[0] // self.R * self.BS


def _index_cache(k: ViewDesc, s: ViewDesc, block_size: Any, stride: Any, D: int) -> IndexCache:
    """`IndexCache` of the kernel's ``indexer_cache_ptr`` (the [blocks, BS, W] cache) and ``indexer_cache_scale_ptr`` (the same bytes
    as f32 [blocks, BS, W / 4], `fused_norm_rope`'s `view(torch.float32)`), at its ``indexer_cache_block_size`` and
    ``indexer_cache_stride`` arguments, which the kernel's addressing reads."""
    if k.rank != 3 or k.itemsize != 1 or k.strides != (k.shape[1] * k.shape[2], k.shape[2], 1):
        raise GeometryError(f"index-K cache is not a row-major byte [blocks, block, width]: {k!r}")
    nb, BS, W = k.shape
    if (block_size, stride) != (BS, W) or W < D + 4 or W % 4 or BS * W % D or BS * D % 4:
        raise GeometryError(f"index-K cache {k!r} at block size {block_size!r} and stride {stride!r} is not D={D} bytes and a "
                            "4-byte scale a slot in whole D-byte rows")
    SW = BS * W // 4
    if s.alloc != k.alloc or s.dtype != "float32" or 4 * s.offset != k.offset or s.shape != (nb, BS, W // 4) \
            or s.strides != (SW, W // 4, 1):
        raise GeometryError(f"index scale cache {s!r} is not the index-K cache {k!r} as f32")
    return IndexCache(ViewDesc(k.alloc, k.offset, (nb * BS * W // D, D), (D, 1), k.dtype, k.device),
                      ViewDesc(s.alloc, s.offset + BS * D // 4, (nb * SW - BS * D // 4,), (1,), s.dtype, s.device),
                      BS, BS * W // D, SW)


def _pin_topk(node: TreeNode, ctx: StepContext, topk: Any) -> Unsupported | None:
    if not isinstance(topk, ViewDesc) or topk.dtype != "int32" or topk.rank != 2 or topk.shape[1] != 2048 or topk.strides != (2048, 1):
        return unsupported(node, "topk_indices_ptr is not a contiguous i32 [capacity,2048] view", topk=repr(topk))
    state = _state(ctx)
    old = state["topk"]
    identity = (topk.alloc, topk.offset, topk.shape[1], topk.strides)
    if old is not None and old != identity:
        return unsupported(node, "IndexShare layer does not use the indexer layers' top-k allocation", observed=identity, established=old)
    state["topk"] = identity
    return None


def _topk_rows(node: TreeNode, ctx: StepContext, out: ViewDesc) -> slice | Unsupported:
    """The step rows a top-k launch writes: its output is rows [lo, lo + m) of the top-k allocation `_pin_topk` established (the
    prefill chunk's `topk_indices_buffer[token_start:token_end]`, the decodes' leading rows)."""
    est = _state(ctx)["topk"]
    lo, rem = divmod(out.offset - est[1], 2048) if est is not None else (0, 1)
    if est is None or (out.alloc, out.shape[1], out.strides) != (est[0], est[2], est[3]) or rem or not 0 <= lo <= len(ctx.start.rows) - out.shape[0]:
        return unsupported(node, "top-k output is not a run of the step's rows of the indexer layers' top-k allocation", output=repr(out),
                           established=est, step_rows=len(ctx.start.rows))
    return slice(lo, lo + out.shape[0])


#: `_fused_norm_rope_kernel`'s constexprs as GLM-5.3 launches it by its latent cache: bf16 rows of 576 words, `fp8_ds_mla` entries
#: of four 128-value tiles (``MLA_CACHE_DS_MLA``), and e4m3 rows of 576 bytes (``MLA_CACHE_FP8``, `--kv-cache-dtype fp8`)
NORM_PINS = {
    "bf16": {"Q_DIM": 2048, "Q_BLOCK_SIZE": 2048, "KV_DIM": 512, "KPE_HALF_ROT_DIM": 32,
            "MLA_CACHE_BLOCK_SIZE": 64, "MLA_CACHE_FP8": False, "MLA_CACHE_DS_MLA": False,
            "MLA_NUM_TILES": 1, "MLA_TILE_DIM": 1, "TOPK": 2048, "TOPK_BLOCK_SIZE": 1024,
            "INDEX_ROPE_INTERLEAVE": True},
}
NORM_PINS["ds_mla"] = {**NORM_PINS["bf16"], "MLA_CACHE_DS_MLA": True, "MLA_NUM_TILES": 512 // DS_MLA_TILE, "MLA_TILE_DIM": DS_MLA_TILE}
NORM_PINS["fp8"] = {**NORM_PINS["bf16"], "MLA_CACHE_FP8": True}


#: `_fused_norm_rope_kernel`'s arguments that hold a row a token
NORM_ROW_ARGS = ("q_c_ptr", "q_c_out_ptr", "kv_ptr", "kpe_ptr", "kv_out_ptr", "kpe_out_ptr", "index_k_ptr")


@dataclass
class DsaNormRope:
    """The recorded ``_fused_norm_rope_kernel`` as four per-token computations; under ``MLA_CACHE_DS_MLA`` its kv norm and k rotation
    are one `DsaLatentRowDsMla_v1` a token, whose bf16 row is the launch's kv and k_pe outputs and, with its NoPE bytes and scales, the
    token's `fp8_ds_mla` cache entry; under ``MLA_CACHE_FP8`` one `DsaLatentRowFp8_v1` a token, over the layer's k_scale,, whose bf16 row is those outputs and
    whose e4m3 row the token's cache entry."""

    name = "dsa.fused_norm_rope"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if not isinstance(node.enter, TritonLaunch) or triton_name(node) != NORM_KERNEL:
            return None
        a, c = bound_args(node), node.enter.constexprs
        if node.enter.src_sha != NORM_SRC_SHA or node.enter.num_warps != 4 or node.enter.num_stages != 3:
            return unsupported(node, "fused norm/RoPE source or launch geometry differs from the recorded GLM-5.3 pin",
                               src_sha=node.enter.src_sha, num_warps=node.enter.num_warps, num_stages=node.enter.num_stages)
        ds, fp8 = c.get("MLA_CACHE_DS_MLA") is True, c.get("MLA_CACHE_FP8") is True
        bad = {k: (c.get(k), v) for k, v in NORM_PINS["ds_mla" if ds else "fp8" if fp8 else "bf16"].items() if c.get(k) != v}
        if bad:
            return unsupported(node, "fused norm/RoPE constexprs differ from the recorded GLM-5.3 pin", mismatches=bad)
        q, qo, qw = a.get("q_c_ptr"), a.get("q_c_out_ptr"), a.get("q_rms_norm_w_ptr")
        kv, kvw = a.get("kv_ptr"), a.get("kv_rms_norm_w_ptr")
        kpe, cs = a.get("kpe_ptr"), a.get("kpe_rope_cos_sin_cache_ptr")
        latent = a.get("mla_cache_ptr")
        if not (isinstance(q, ViewDesc) and isinstance(qo, ViewDesc) and isinstance(qw, ViewDesc) and isinstance(kv, ViewDesc) and isinstance(kvw, ViewDesc) and isinstance(kpe, ViewDesc) and isinstance(cs, ViewDesc) and isinstance(latent, ViewDesc)):
            return unsupported(node, "fused norm/RoPE pointer arguments are not bound", args={k: repr(v) for k, v in a.items() if k.endswith("_ptr")})
        M = draft.live_rows(ctx, q.shape[0])
        if q.shape[0] != M:     # a padded launch: its leading rows are the step's or the pass's
            a = {**a, **{k: sub_rows(a[k], 0, M) for k in NORM_ROW_ARGS if isinstance(a.get(k), ViewDesc) and a[k].shape[:1] == q.shape[:1]}}
            q, qo, kv, kpe = (a.get(k) for k in ("q_c_ptr", "q_c_out_ptr", "kv_ptr", "kpe_ptr"))
        pos = step_positions(node, ctx, a.get("pos_ptr"), M)
        if isinstance(pos, Unsupported):
            return pos
        if len(ctx.start.rows) != M or q.shape != (M, 2048) or qo.shape != (M, 2048) or kv.shape != (M, 512) or kpe.shape != (M, 64):
            return unsupported(node, "fused norm/RoPE rows or GLM-5.3 dimensions differ", q=repr(q), q_out=repr(qo), kv=repr(kv), kpe=repr(kpe),
                               step_rows=len(ctx.start.rows))
        if ds or fp8:
            if not (q.dtype == qo.dtype == qw.dtype == kv.dtype == kvw.dtype == kpe.dtype == cs.dtype == "bfloat16") \
                    or latent.dtype != "float8_e4m3fn":
                return unsupported(node, "fused norm/RoPE is not bf16 over an e4m3 cache", latent=repr(latent))
        elif not (q.dtype == qo.dtype == qw.dtype == kv.dtype == kvw.dtype == kpe.dtype == cs.dtype == latent.dtype == "bfloat16"):
            return unsupported(node, "fused norm/RoPE is not entirely bf16")
        if qw.shape != (2048,) or kvw.shape != (512,) or cs.rank != 2 or cs.shape[1] != 64 or not is_row_major(cs):
            return unsupported(node, "norm weights or GPT-J rotary table have the wrong shape", qw=repr(qw), kvw=repr(kvw), cs=repr(cs))
        if any(p < 0 or p >= cs.shape[0] for p in pos):
            return unsupported(node, "a position is outside the GPT-J rotary table", positions=pos[:8], table_rows=cs.shape[0])
        qeps, kveps = as_float(a.get("q_rms_eps")), as_float(a.get("kv_rms_eps"))
        q_norm = Compute(bind(DsaRMSNorm, N=2048, EPS=qeps), M, (PerRow(q), Shared(qw)), (PerRow(qo),), (node.id,),
                         hint=f"{_module(node)}/q_a_layernorm", kernels=(NORM_KERNEL,), attribution=tuple(ctx.start.rows),
                         pattern=self.name, roots=(None, _root(ctx, qw))) if qeps is not None else None
        if ds or fp8:
            made = (self._ds_mla if ds else self._e4m3)(node, ctx, a, M, pos, kveps)
            if isinstance(made, Unsupported):
                return made
            if q_norm is None:
                return unsupported(node, "norm epsilons are not static floats", q_eps=repr(a.get("q_rms_eps")), kv_eps=repr(a.get("kv_rms_eps")))
            cache_parts, cache, slots = made
            parts: list[Compute | Transparent] = [q_norm, *cache_parts]
            ms = _module_state(ctx, node)
            ms.update({"ds_mla" if ds else "latent": cache, "slots": slots})
        else:
            try:
                latent_rows = _slot_rows(latent, 576)
            except GeometryError as e:
                return unsupported(node, str(e))
            slots = _slots(node, ctx, M, latent_rows.shape[0])
            if isinstance(slots, Unsupported):
                return slots
            kv_cache = ViewDesc(latent_rows.alloc, latent_rows.offset, (latent_rows.shape[0], 512), (576, 1), "bfloat16", latent_rows.device)
            kpe_cache = ViewDesc(latent_rows.alloc, latent_rows.offset + 512, (latent_rows.shape[0], 64), (576, 1), "bfloat16",
                                 latent_rows.device)
            if q_norm is None or kveps is None:
                return unsupported(node, "norm epsilons are not static floats", q_eps=repr(a.get("q_rms_eps")), kv_eps=repr(a.get("kv_rms_eps")))
            parts = [
                q_norm,
                Compute(bind(DsaRMSNorm, N=512, EPS=kveps), M, (PerRow(kv), Shared(kvw)), (Gather(kv_cache, slots),), (),
                        hint=f"{_module(node)}/kv_a_layernorm", pattern=self.name, roots=(None, _root(ctx, kvw))),
                Compute(bind(RoPEHeadGptJV2, D=64), M, (PerRow(kpe), Gather(cs, pos)), (Gather(kpe_cache, slots),), (),
                        hint=f"{_module(node)}/k_pe", pattern=self.name, roots=(None, _root(ctx, cs))),
            ]
            ms = _module_state(ctx, node)
            ms.update({"latent": latent_rows, "kv": kv_cache, "kpe": kpe_cache, "slots": slots})
        has = c.get("HAS_INDEXER") is True
        if has:
            ik, iw, ib, ics = (a.get(k) for k in ("index_k_ptr", "index_k_layer_norm_w_ptr", "index_k_layer_norm_bias_ptr",
                                                   "index_k_rope_cos_sin_cache_ptr"))
            ikc, isc = a.get("indexer_cache_ptr"), a.get("indexer_cache_scale_ptr")
            if not (isinstance(ik, ViewDesc) and isinstance(iw, ViewDesc) and isinstance(ib, ViewDesc) and isinstance(ics, ViewDesc) and isinstance(ikc, ViewDesc) and isinstance(isc, ViewDesc)):
                return unsupported(node, "indexer-layer norm/RoPE pointers are not bound")
            if c.get("INDEX_K_DIM") != 128 or c.get("INDEX_K_BLOCK_SIZE") != 128 or c.get("INDEX_K_HALF_ROT_DIM") != 32:
                return unsupported(node, "index-K dimensions differ from the recorded GLM-5.3 pin")
            if ik.shape != (M, 128) or iw.shape != (128,) or ib.shape != (128,) or ics.rank != 2 or ics.shape[1] != 64:
                return unsupported(node, "index-K inputs have the wrong shape", index_k=repr(ik), weight=repr(iw), bias=repr(ib), cs=repr(ics))
            try:
                ix = _index_cache(ikc, isc, a.get("indexer_cache_block_size"), a.get("indexer_cache_stride"), 128)
            except GeometryError as e:
                return unsupported(node, str(e))
            if any(s >= ix.slots for s in slots):
                return unsupported(node, "a current-token slot is outside the index-K cache", slots=slots[:8], cache_slots=ix.slots)
            ieps = as_float(a.get("index_k_layer_norm_eps"))
            if ieps is None:
                return unsupported(node, "index-K layer-norm epsilon is not a static float", eps=repr(a.get("index_k_layer_norm_eps")))
            parts.append(Compute(bind(dsa.DsaIndexerKRow, D=128, ROPE=64, EPS=ieps), M,
                                 (PerRow(ik), Shared(iw), Shared(ib), Gather(ics, pos)),
                                 (Gather(ix.rows, tuple(map(ix.row, slots))), Gather(ix.scales, tuple(map(ix.scale, slots)))), (),
                                 hint=f"{_module(node)}/indexer_k", pattern=self.name,
                                 roots=(None, _root(ctx, iw), _root(ctx, ib), _root(ctx, ics))))
            ms.update({"index_cache": ix})
        else:
            if c.get("INDEX_K_DIM") != 1 or c.get("INDEX_K_BLOCK_SIZE") != 1:
                return unsupported(node, "IndexShare layer has unexpected dummy index-K dimensions",
                                   INDEX_K_DIM=c.get("INDEX_K_DIM"), INDEX_K_BLOCK_SIZE=c.get("INDEX_K_BLOCK_SIZE"))
        bad_topk = _pin_topk(node, ctx, a.get("topk_indices_ptr"))
        if bad_topk is not None:
            return bad_topk
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)

    def _ds_mla(self, node: TreeNode, ctx: StepContext, a: dict, M: int, pos: tuple[int, ...], eps: float | None
                ) -> tuple[list[Compute | Transparent], DsMlaCache, tuple[int, ...]] | Unsupported:
        """The token's `DsaLatentRowDsMla_v1` over its kv and k_pe words, which lie adjacent in the qkv_a row, into a fold-private
        bf16 row whose two parts are copied to kv_out and kpe_out; its NoPE bytes and scales, and the row's k_pe, are the token's
        cache entry (`DsMlaCache`)."""
        kv, kvw, kpe, cs = a.get("kv_ptr"), a.get("kv_rms_norm_w_ptr"), a.get("kpe_ptr"), a.get("kpe_rope_cos_sin_cache_ptr")
        kvo, kpo = a.get("kv_out_ptr"), a.get("kpe_out_ptr")
        m, s, r = a.get("mla_cache_ptr"), a.get("mla_cache_ds_scale_ptr"), a.get("mla_cache_ds_rope_ptr")
        if not all(isinstance(v, ViewDesc) for v in (kvo, kpo, s, r)):
            return unsupported(node, "fp8_ds_mla norm/RoPE output or cache pointers are not bound",
                               kv_out=repr(kvo), kpe_out=repr(kpo), ds_scale=repr(s), ds_rope=repr(r))
        KVL, R, TILE = 512, 64, DS_MLA_TILE
        if kpe.alloc != kv.alloc or kpe.offset != kv.offset + KVL or kpe.strides != kv.strides or kv.strides[1] != 1:
            return unsupported(node, "kv and k_pe are not adjacent words of one row", kv=repr(kv), kpe=repr(kpe))
        if kvo.shape != (M, KVL) or kpo.shape != (M, R) or kvo.dtype != "bfloat16" or kpo.dtype != "bfloat16":
            return unsupported(node, "fp8_ds_mla kv and k_pe outputs are not bf16 [M,512] and [M,64]", kv_out=repr(kvo), kpe_out=repr(kpo))
        try:
            cache = _ds_mla_cache(m, s, r, KVL, KVL // TILE, R)
        except GeometryError as e:
            return unsupported(node, str(e))
        if (a.get("mla_cache_block_stride"), a.get("mla_cache_entry_stride")) != (cache.BS * cache.W, cache.W):
            return unsupported(node, "fp8_ds_mla block and entry strides are not the cache's", block_stride=a.get("mla_cache_block_stride"),
                               entry_stride=a.get("mla_cache_entry_stride"), cache=repr(m))
        slots = _slots(node, ctx, M, cache.slots)
        if isinstance(slots, Unsupported):
            return slots
        if eps is None:
            return unsupported(node, "norm epsilons are not static floats", q_eps=repr(a.get("q_rms_eps")), kv_eps=repr(a.get("kv_rms_eps")))
        mod = _module(node)
        row = ViewDesc(scratch_view(kv, node.id, 0, 1).alloc, 0, (M, KVL + R), (KVL + R, 1), "bfloat16", kv.device)
        lo, hi = (ViewDesc(row.alloc, o, (M, w), row.strides, row.dtype, row.device) for o, w in ((0, KVL), (KVL, R)))
        latent = Compute(vocab_kind(ctx, "dsa_latent_row_ds_mla", KVL=KVL, R=R, TILE=TILE, EPS=eps), M,
                         (PerRow(ViewDesc(kv.alloc, kv.offset, (M, KVL + R), kv.strides, kv.dtype, kv.device)), Shared(kvw), Gather(cs, pos)),
                         (PerRow(row), Gather(cache.nope, slots), Gather(cache.scale, slots)), (), hint=f"{mod}/kv_a_layernorm",
                         pattern=self.name, roots=(None, _root(ctx, kvw), _root(ctx, cs)))
        moves = [Transparent("move", (), src=PerRow(lo), dst=PerRow(kvo), rows=M, hint=f"{mod}/kv_c_out", pattern=self.name),
                 Transparent("move", (), src=PerRow(hi), dst=PerRow(kpo), rows=M, hint=f"{mod}/k_pe_out", pattern=self.name),
                 Transparent("move", (), src=PerRow(hi), dst=Gather(cache.rope, slots), rows=M, hint=f"{mod}/k_pe cache", pattern=self.name)]
        return [latent, *moves], cache, slots

    def _e4m3(self, node: TreeNode, ctx: StepContext, a: dict, M: int, pos: tuple[int, ...], eps: float | None
              ) -> tuple[list[Compute | Transparent], ViewDesc, tuple[int, ...]] | Unsupported:
        """The token's `DsaLatentRowFp8_v1` over its adjacent kv and k_pe words and the layer's k_scale: its bf16 row, into a fold-private row whose two parts
        are copied to kv_out and kpe_out, and its e4m3 row, the token's slot of the [blocks, 64, 576] e4m3 cache."""
        kv, kvw, kpe, cs = a.get("kv_ptr"), a.get("kv_rms_norm_w_ptr"), a.get("kpe_ptr"), a.get("kpe_rope_cos_sin_cache_ptr")
        kvo, kpo, m, ks = a.get("kv_out_ptr"), a.get("kpe_out_ptr"), a.get("mla_cache_ptr"), a.get("mla_cache_scale_ptr")
        if not all(isinstance(v, ViewDesc) for v in (kvo, kpo, ks)):
            return unsupported(node, "fp8 cache norm/RoPE outputs or k_scale are not bound", kv_out=repr(kvo), kpe_out=repr(kpo),
                               k_scale=repr(ks))
        if ks.dtype != "float32" or ks.numel != 1:
            return unsupported(node, "fp8 cache k_scale is not one f32", k_scale=repr(ks))
        KVL, R = 512, 64
        if kpe.alloc != kv.alloc or kpe.offset != kv.offset + KVL or kpe.strides != kv.strides or kv.strides[1] != 1:
            return unsupported(node, "kv and k_pe are not adjacent words of one row", kv=repr(kv), kpe=repr(kpe))
        if kvo.shape != (M, KVL) or kpo.shape != (M, R) or kvo.dtype != "bfloat16" or kpo.dtype != "bfloat16":
            return unsupported(node, "fp8 cache kv and k_pe outputs are not bf16 [M,512] and [M,64]", kv_out=repr(kvo), kpe_out=repr(kpo))
        try:
            rows = _slot_rows(m, KVL + R)
        except GeometryError as e:
            return unsupported(node, str(e))
        if (a.get("mla_cache_block_stride"), a.get("mla_cache_entry_stride")) != (m.strides[0], m.strides[1]):
            return unsupported(node, "fp8 cache block and entry strides are not the cache's", block_stride=a.get("mla_cache_block_stride"),
                               entry_stride=a.get("mla_cache_entry_stride"), cache=repr(m))
        slots = _slots(node, ctx, M, rows.shape[0])
        if isinstance(slots, Unsupported):
            return slots
        if eps is None:
            return unsupported(node, "norm epsilons are not static floats", q_eps=repr(a.get("q_rms_eps")), kv_eps=repr(a.get("kv_rms_eps")))
        mod = _module(node)
        row = ViewDesc(scratch_view(kv, node.id, 0, 1).alloc, 0, (M, KVL + R), (KVL + R, 1), "bfloat16", kv.device)
        lo, hi = (ViewDesc(row.alloc, o, (M, w), row.strides, row.dtype, row.device) for o, w in ((0, KVL), (KVL, R)))
        latent = Compute(vocab_kind(ctx, "dsa_latent_row_fp8", KVL=KVL, R=R, EPS=eps), M,
                         (PerRow(ViewDesc(kv.alloc, kv.offset, (M, KVL + R), kv.strides, kv.dtype, kv.device)), Shared(kvw), Gather(cs, pos),
                          Shared(ks)), (PerRow(row), Gather(rows, slots)), (), hint=f"{mod}/kv_a_layernorm", kernels=(NORM_KERNEL,),
                         pattern=self.name, roots=(None, _root(ctx, kvw), _root(ctx, cs), _root(ctx, ks)))
        moves = [Transparent("move", (), src=PerRow(lo), dst=PerRow(kvo), rows=M, hint=f"{mod}/kv_c_out", pattern=self.name),
                 Transparent("move", (), src=PerRow(hi), dst=PerRow(kpo), rows=M, hint=f"{mod}/k_pe_out", pattern=self.name)]
        return [latent, *moves], rows, slots


@dataclass
class DsaQ:
    """The recorded ``_fused_q_kernel`` as GPT-J RoPE and optional index-Q."""

    name = "dsa.fused_q"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if not isinstance(node.enter, TritonLaunch) or triton_name(node) != Q_KERNEL:
            return None
        a, c = bound_args(node), node.enter.constexprs
        if node.enter.src_sha != Q_SRC_SHA or node.enter.num_warps != 1 or node.enter.num_stages != 3:
            return unsupported(node, "fused-q source or launch geometry differs from the recorded GLM-5.3 pin",
                               src_sha=node.enter.src_sha, num_warps=node.enter.num_warps, num_stages=node.enter.num_stages)
        pins = {"NUM_Q_HEADS": 8, "Q_PE_HALF_ROT_DIM": 32, "QL_NOPE_DIM": 512, "QL_NOPE_BLOCK": 512,
                "INDEX_ROPE_INTERLEAVE": True, "QUANTIZE_MQA": False}
        bad = {k: (c.get(k), v) for k, v in pins.items() if c.get(k) != v}
        if bad:
            return unsupported(node, "fused-q constexprs differ from the recorded GLM-5.3 pin", mismatches=bad)
        q, qo, cs = a.get("q_pe_ptr"), a.get("q_pe_out_ptr"), a.get("q_pe_cos_sin_ptr")
        if not (isinstance(q, ViewDesc) and isinstance(qo, ViewDesc) and isinstance(cs, ViewDesc)):
            return unsupported(node, "fused-q RoPE pointers are not bound")
        M = q.shape[0]
        pos = step_positions(node, ctx, a.get("pos_ptr"), M)
        if isinstance(pos, Unsupported):
            return pos
        if q.shape != (M, 8, 64) or qo.shape != (M, 8, 64) or q.dtype != "bfloat16" or qo.dtype != "bfloat16" \
                or cs.dtype != "bfloat16" or cs.rank != 2 or cs.shape[1] != 64:
            return unsupported(node, "fused-q RoPE views differ from bf16 [M,8,64]", q=repr(q), q_out=repr(qo), cs=repr(cs))
        # the Build calls RoPEHeadGptJ_v2 per (token, head), token-major (`vllm_dsa` dsa_q): one row per head over [M*8, 64]
        if q.strides[0] != 8 * q.strides[1] or qo.strides[0] != 8 * qo.strides[1]:
            return unsupported(node, "fused-q RoPE views do not flatten to [M*8, 64] head rows", q=repr(q), q_out=repr(qo))
        qh = ViewDesc(q.alloc, q.offset, (M * 8, 64), q.strides[1:], q.dtype, q.device)
        qoh = ViewDesc(qo.alloc, qo.offset, (M * 8, 64), qo.strides[1:], qo.dtype, qo.device)
        parts: list[Compute] = [
            Compute(bind(RoPEHeadGptJV2, D=64), M * 8, (PerRow(qh), Gather(cs, tuple(p for p in pos for _ in range(8)))), (PerRow(qoh),),
                    (node.id,), hint=f"{_module(node)}/q_pe", kernels=(Q_KERNEL,),
                    attribution=tuple(r for r in ctx.start.rows for _ in range(8)), pattern=self.name, roots=(None, _root(ctx, cs)))
        ]
        ms = _module_state(ctx, node)
        ms.update({"q_rope": qo, "q_v": a.get("ql_nope_ptr")})
        if c.get("HAS_INDEXER") is True:
            iq, ics, iw = a.get("index_q_ptr"), a.get("index_q_cos_sin_ptr"), a.get("index_weights_ptr")
            iqo, iwo = a.get("index_q_fp8_ptr"), a.get("index_weights_out_ptr")
            if not (isinstance(iq, ViewDesc) and isinstance(ics, ViewDesc) and isinstance(iw, ViewDesc) and isinstance(iqo, ViewDesc)
                    and isinstance(iwo, ViewDesc)):
                return unsupported(node, "indexer-layer fused-q pointers are not bound")
            if c.get("NUM_INDEX_Q_HEADS") != 32 or c.get("INDEX_Q_HEAD_DIM") != 128 or c.get("INDEX_Q_HALF_ROT_DIM") != 32:
                return unsupported(node, "index-Q dimensions differ from the recorded GLM-5.3 pin")
            if iq.shape != (M, 32, 128) or iw.shape != (M, 32) or iqo.shape != (M, 32, 128) or iwo.shape != (M, 32):
                return unsupported(node, "index-Q views have the wrong shape", q=repr(iq), weights=repr(iw), q_out=repr(iqo), weights_out=repr(iwo))
            ss, hs = as_float(a.get("index_weights_softmax_scale")), as_float(a.get("index_weights_head_scale"))
            if ss is None or hs is None or not math.isclose(ss, 128 ** -0.5, rel_tol=1e-15) or not math.isclose(hs, 32 ** -0.5, rel_tol=1e-15):
                return unsupported(node, "index-Q scales differ from D^-0.5 and H^-0.5", softmax_scale=a.get("index_weights_softmax_scale"),
                                   head_scale=a.get("index_weights_head_scale"))
            parts.append(Compute(bind(dsa.DsaIndexerQ, H=32, D=128, ROPE=64), M,
                                 (PerRow(iq), Gather(ics, pos), PerRow(iw)), (PerRow(iqo), PerRow(iwo)), (),
                                 hint=f"{_module(node)}/indexer_q", pattern=self.name, roots=(None, _root(ctx, ics), None)))
            ms.update({"index_q": iqo, "index_weights": iwo, "mqa_after": node.id, "mqa_launches": _indexer_launches(ctx)})
        else:
            if c.get("NUM_INDEX_Q_HEADS") != 1 or c.get("INDEX_Q_HEAD_DIM") != 1:
                return unsupported(node, "IndexShare layer has unexpected dummy index-Q dimensions")
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)


@dataclass
class DsaMqaAllocation:
    """The f32 allocation DeepGEMM fills without an observer dispatch event: one per launch of the layer's indexer, in vLLM's order --
    each prefill chunk's ``fp8_mqa_logits`` ``[align(rows, 4), width]``, its row of request j at position p holding p + 1 logits from
    column ``cu_j`` (the request's first key among the chunk's gathered keys, `DsaMqaGather`), then the decodes' ``fp8_paged_mqa_logits``
    ``[decode rows, width]`` from column 0.  A request whose rows × keys pass vLLM's logits budget alone (`vllm_dsa.MAX_LOGITS`) is
    launched in runs of ``MAX_LOGITS // keys`` rows (`split_indexer_prefill_chunks`), each an allocation over the keys its one
    gather staged."""

    name = "dsa.mqa_logits.invisible_deepgemm"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or not op_name(node.op).startswith("empty"):
            return None
        ms = _module_state(ctx, node)
        if not ms.get("mqa_after") or node.id <= ms["mqa_after"]:
            return None
        outs = node.output_views()
        if len(outs) != 1 or outs[0].dtype != "float32" or outs[0].rank != 2:
            return None
        out = outs[0]
        if ms.get("mqa_keys") is None and not ms.get("mqa_rest") and not ms["mqa_launches"][0]:
            return None
        q, w, ix = (ms.get(k) for k in ("index_q", "index_weights", "index_cache"))
        if not (isinstance(q, ViewDesc) and isinstance(w, ViewDesc) and isinstance(ix, IndexCache)):
            return unsupported(node, "invisible MQA allocation lacks the fused-q or index-cache views", module=_module(node))
        launch = self._launch(node, ctx, ms, out)
        if isinstance(launch, Unsupported):
            return launch
        parts: list[Compute] = []
        tp, _recorded = target_of(ctx)
        for r, (i, cu) in enumerate(launch):
            req, position = ctx.start.rows[i]
            n = int(position) + 1
            try:
                slots = kv_slot_rows(ctx, req, n, layer=_module(node))
            except GeometryError as e:
                return unsupported(node, str(e), request=req, T=n)
            if cu + n > out.shape[1] or slots.most() >= ix.slots:
                return unsupported(node, "MQA row or cache does not cover its valid keys", T=n, first_key=cu, output_width=out.shape[1],
                                   cache_slots=ix.slots)
            ov = ViewDesc(out.alloc, out.offset + r * out.strides[0] + cu, (1, n), (out.strides[0], 1), out.dtype, out.device)
            ms.setdefault("mqa_rows", {})[i] = ov
            parts.append(Compute(_targets().mqa_logits_spec(tp, n, 32, 128), 1,
                                 (PerRow(_one_row(q, i)), PerRow(_one_row(w, i)),
                                  GatherMany(ix.rows, (slots.mapped(("index row", ix.R, ix.BS), ix.row),)),
                                  GatherMany(ix.scales, (slots.mapped(("index scale", ix.SW, ix.BS), ix.scale),))),
                                 (PerRow(ov),), (node.id,) if not parts else (), hint=f"{_module(node)}/mqa[t={position}]",
                                 kernels=("fp8_mqa_logits", "fp8_paged_mqa_logits"), attribution=((req, int(position)),), pattern=self.name))
        if not any(ms["mqa_launches"]) and not ms.get("mqa_rest"):
            ms.pop("mqa_after", None)
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)

    @staticmethod
    def _launch(node: TreeNode, ctx: StepContext, ms: dict, out: ViewDesc) -> list[tuple[int, int]] | Unsupported:
        """(step row, first key column) of each logits row the allocation holds: the next prefill chunk when a gather staged its keys,
        the next run of rows of a request launched in several (``mqa_rest``: its rows left, a launch's rows and its keys), else the decodes."""
        decode, prefill = ms["mqa_launches"]
        keys, rest = ms.pop("mqa_keys", None), ms.pop("mqa_rest", None)
        more: list[tuple[int, int]] = []
        if keys is not None:
            rows, total = [], 0
            while prefill and total < keys:
                req, rws = prefill.pop(0)
                rows += [(i, total) for i in rws]
                total += int(ctx.start.seq_lens.get(req, 0))
            run = max(1, MAX_LOGITS // total) if total else len(rows)
        elif rest:
            rows, run, total = rest
            keys = total
        if keys is not None:
            rows, more = rows[:run], rows[run:]
            height = -(-len(rows) // 4) * 4
        else:
            rows, total, height = [(i, 0) for i in decode], 0, len(decode)
            decode.clear()
        if more:
            ms["mqa_rest"] = (more, run, total)
        if not rows or total != (keys or 0) or out.shape[0] != height or not is_row_major(out):
            return unsupported(node, "MQA logits allocation is not the next indexer launch's: a prefill chunk of whole requests over the keys "
                               "its gather staged ([align(rows, 4), width]), else the decodes ([rows, width])", allocation=repr(out),
                               gathered_keys=keys, request_keys=total, rows=len(rows))
        return rows


@dataclass
class DsaMqaGather:
    """DeepGEMM's K-cache gather is a staging copy; the MQA Definition reads the cache directly.  The number of keys it stages names the
    prefill chunk the next logits allocation holds (`DsaMqaAllocation`)."""

    name = "dsa.mqa_cache_gather"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != MQA_STAGE:
            return None
        dst = bound_args(node).get("dst_k", bound_args(node).get("arg1"))
        if not isinstance(dst, ViewDesc) or dst.rank != 2:
            return unsupported(node, "indexer K-cache gather destination is not a [keys, D] view", dst_k=repr(dst))
        _module_state(ctx, node)["mqa_keys"] = dst.shape[0]
        return Transparent("noop", tuple(sorted(node.ids())), hint=f"{_module(node)}/indexer K-cache staging",
                           kernels=(MQA_STAGE,), pattern=self.name)


@dataclass
class DsaTopK:
    """The top-k dispatches (prefill, and cc 9.0's and cc 10.x's decode): a row of at most TOPK keys as ``DsaTopKShortRow_v1``, and
    a longer one, from the canonical selectors only, as ``DsaTopKRow_v1{N}`` of its MQA logits row (`DsaMqaAllocation`).  A longer
    row's sparse MLA reads its selected rows through the concentrator (`dsa_trtllm.long_row_rows`), so beside its indices the row keeps, in
    fold-private bits, its mask at its size class (``DsaTopKMask_v1`` of its logits and the class's pad scores) and the
    concentrator's settings for it (``DsaButterflySettings_v1``): the step's `long_rows`, which the layers sharing the indices read."""

    name = "dsa.topk_short_row"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        name = op_name(node.op)
        if node.is_triton or name not in (TOPK_PREFILL, TOPK_DECODE, TOPK_PERSISTENT):
            return None
        a = bound_args(node)
        long = _state(ctx).pop("long_rows", {})     # the rows this call writes lose their settings, and all do where it names none
        masks = _state(ctx).pop("long_masks", {})   # and their masks, which the masked MHA prefill reads (`dsa_masked`)
        if name == TOPK_PERSISTENT:
            pos = node.enter.args
            out, topk = (pos[2], pos[4]) if len(pos) >= 5 else (None, None)
        else:
            out = a.get("indices") if name == TOPK_PREFILL else a.get("output")
            topk = a.get("topK") if name == TOPK_PREFILL else a.get("k")
        if not isinstance(out, ViewDesc) or topk != 2048 or out.dtype != "int32" or out.rank != 2 or out.shape[1] != 2048 \
                or not is_row_major(out):
            return unsupported(node, "top-k output is not contiguous i32 [rows,2048]", output=repr(out), topk=topk)
        rows = _topk_rows(node, ctx, out)
        if isinstance(rows, Unsupported):
            return rows
        parts: list[Compute] = []
        long = {r: kept for r, kept in long.items() if not rows.start <= r < rows.stop}
        masks = {r: kept for r, kept in masks.items() if not rows.start <= r < rows.stop}
        kernel = {TOPK_PREFILL: "topKPerRowPrefill", TOPK_DECODE: "cooperative_topk", TOPK_PERSISTENT: "persistent_topk"}[name]
        logits = a.get("logits", node.enter.args[0] if node.enter.args else None)
        mqa = _module_state(ctx, node).get("mqa_rows", {})
        at = [0, 0]
        for i, (req, position) in enumerate(ctx.start.rows[rows]):
            n = int(position) + 1
            more: list[Compute] = []
            if n <= 2048:
                spec, ins = bind(dsa.DsaTopKShortRow, TOPK=2048), (Const(32, n, "len"),)
            elif op_parts(node.op)[0] != CANONICAL_TOPK_NS:
                return unsupported(node, "DSA top-k row past TOPK keys from vLLM's own selector, which places it by atomics: only the "
                                   f"canonical selectors ({CANONICAL_TOPK_NS}) are bound there", position=position, keys=n, TOPK=2048)
            else:
                ov = mqa.get(rows.start + i)
                if not isinstance(ov, ViewDesc) or not isinstance(logits, ViewDesc) or ov.alloc != logits.alloc or ov.shape != (1, n):
                    return unsupported(node, "canonical top-k row's logits are not its MQA logits row", position=position, keys=n,
                                       logits=repr(logits), mqa_row=repr(ov))
                spec, ins = bind(dsa_topk_mask.DsaTopKRow, N=n, TOPK=2048), (PerRow(ov),)
                N = long_row_keys(n, 2048)
                S = dsa_topk_mask.butterfly_switches(N, 2048)
                mask, sw = scratch_rows(out, node.id, 0, at[0], 1, N), scratch_rows(out, node.id, 1, at[1], 1, S)
                at = [at[0] + N, at[1] + S]
                scores = Pieces(((ov, Const(32, PAD_SCORE, "pad", shared=True, count=N - n)),)) if n < N else PerRow(ov)
                more = [Compute(bind(dsa_topk_mask.DsaTopKMask, N=N, TOPK=2048), 1, (scores,), (PerRow(mask),), (),
                                hint=f"{_module(node)}/topk_mask[t={position}]", kernels=(kernel,),
                                attribution=((req, int(position)),), pattern=self.name),
                        Compute(bind(dsa_topk_mask.DsaButterflySettings, N=N, K=2048), 1, (PerRow(mask),), (PerRow(sw),), (),
                                hint=f"{_module(node)}/topk_settings[t={position}]", kernels=(kernel,),
                                attribution=((req, int(position)),), pattern=self.name)]
                long[rows.start + i] = (N, sw)
                masks[rows.start + i] = (N, mask)
            parts.append(Compute(spec, 1, ins, (PerRow(_one_row(out, i)),), (node.id,) if not parts else (),
                                 hint=f"{_module(node)}/topk[t={position}]", kernels=(kernel,),
                                 attribution=((req, int(position)),), pattern=self.name))
            parts += more
        _state(ctx)["long_rows"] = long
        _state(ctx)["long_masks"] = masks
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)


#: the request-index conversion's constexprs and warps by ``COUNT_VALID``: FA3's over the bf16 cache counts each row's valid slots
#: and compacts them in one 2048-column tile; FlashMLA's over `fp8_ds_mla` converts 128 columns a program and counts none
INDEX_SHARE_PINS = {
    True: ({"BLOCK_SIZE": 64, "BLOCK_STRIDE_ROWS": 64, "BLOCK_N": 2048, "HAS_PREFILL": False,
            "COUNT_VALID": True, "SINGLE_TILE": True, "COMPACT_TO_FRONT": True,
            "DCP_SIZE": 1, "DCP_RANK": 0, "DCP_INTERLEAVE": 1}, 8),
    False: ({"BLOCK_SIZE": 64, "BLOCK_STRIDE_ROWS": 64, "BLOCK_N": 128, "HAS_PREFILL": False,
             "COUNT_VALID": False, "SINGLE_TILE": False, "COMPACT_TO_FRONT": False,
             "DCP_SIZE": 1, "DCP_RANK": 0, "DCP_INTERLEAVE": 1}, 4),
}


@dataclass
class DsaIndexShare:
    """The pinned request-index to physical-slot copy between top-k and sparse FA3.

    The conversion is staging: ``SparseMlaSplit`` reads the selected latent-cache rows directly through ``GatherMany``.  This pattern
    nevertheless verifies that each layer's FA3 page table is produced from the one top-k allocation shared by full and IndexShare
    layers, then records that output for ``DsaSparseMla``.
    """

    name = "dsa.index_share_copy"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if not isinstance(node.enter, TritonLaunch) or node.enter.fn != INDEX_SHARE_KERNEL:
            return None
        a, c = bound_args(node), node.enter.constexprs
        counted = c.get("COUNT_VALID") is not False
        pins, warps = INDEX_SHARE_PINS[counted]
        bad = {k: (c.get(k), v) for k, v in pins.items() if c.get(k) != v}
        if node.enter.src_sha != INDEX_SHARE_SRC_SHA or node.enter.num_warps != warps or node.enter.num_stages != 3 or bad:
            return unsupported(node, "IndexShare conversion source or launch geometry differs from the recorded GLM-5.3 pin",
                               src_sha=node.enter.src_sha, num_warps=node.enter.num_warps, num_stages=node.enter.num_stages,
                               mismatches=bad)
        req, blocks, source, out, valid = (a.get(k) for k in
                                           ("req_id_ptr", "block_table_ptr", "token_indices_ptr", "out_ptr", "valid_count_ptr"))
        if not (isinstance(req, ViewDesc) and isinstance(blocks, ViewDesc) and isinstance(source, ViewDesc) and isinstance(out, ViewDesc)
                and (isinstance(valid, ViewDesc) if counted else valid is None)):
            return unsupported(node, "IndexShare conversion pointers are not bound")
        M = mqa_rows(ctx, req.numel) or len(ctx.start.rows)     # the step's rows, or its decode rows beside a dense prefill
        if req.shape != (M,) or req.dtype != "int32" or blocks.dtype != "int32" or blocks.rank != 2 \
                or source.shape != out.shape or source.shape != (M, 2048) or source.dtype != out.dtype or source.dtype != "int32" \
                or (counted and (valid.shape != (M,) or valid.dtype != "int32")) or not is_row_major(source) or not is_row_major(out):
            return unsupported(node, "IndexShare conversion views differ from the pinned i32 layouts",
                               req=repr(req), block_table=repr(blocks), source=repr(source), out=repr(out), valid=repr(valid))
        established = _state(ctx).get("topk")
        source_id = (source.alloc, source.offset, source.shape[1], source.strides)
        if established is None or source_id != established:
            return unsupported(node, "IndexShare conversion does not read the shared top-k allocation",
                               source=source_id, established=established)
        _module_state(ctx, node)["page_table"] = (out.alloc, out.offset, out.shape[1], out.strides)
        return Transparent("noop", tuple(sorted(node.ids())), hint=f"{_module(node)}/IndexShare top-k staging",
                           kernels=("ConvertReqIndexToGlobalIndexKernel",), pattern=self.name)


@dataclass
class DsaSparseMla:
    """FA3 sparse MLA at vLLM's per-row default split count."""

    name = "dsa.fa3_sparse_mla_split"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != FA3_OP or "_vllm_fa3_C" not in node.op:
            return None
        a, outs = bound_args(node), node.output_views()
        q, qv, k, v = a.get("q"), a.get("q_v"), a.get("k"), a.get("v")
        if not (isinstance(q, ViewDesc) and isinstance(qv, ViewDesc) and isinstance(k, ViewDesc) and isinstance(v, ViewDesc)) or not outs:
            return unsupported(node, "FA3 sparse MLA q/q_v/k/v/out pointers are not bound")
        out = outs[0]
        M, NH, DR, DV = q.shape[0], q.shape[1], q.shape[2], qv.shape[2]
        if (len(ctx.start.rows), 8, 64, 512) != (M, NH, DR, DV) or qv.shape != (M, NH, DV) or out.shape != (M, NH, DV):
            return unsupported(node, "FA3 sparse MLA views differ from [M,8,64]/[M,8,512]", q=repr(q), q_v=repr(qv), out=repr(out))
        if not (q.dtype == qv.dtype == k.dtype == v.dtype == out.dtype == "bfloat16"):
            return unsupported(node, "FA3 sparse MLA views are not bf16")
        pins = {
            "k_new": None, "v_new": None, "out": None, "max_seqlen_q": 1, "max_seqlen_k": 2048,
            "softmax_scale": 0.0625, "is_causal": True, "window_size_left": -1, "window_size_right": -1,
            "softcap": 0.0, "is_rotary_interleaved": True, "scheduler_metadata": None, "pack_gqa": None,
            "sm_margin": 0, "s_aux": None, "cp_world_size": 1, "cp_rank": 0, "cp_tot_seqused_k": None,
        }
        bad = {key: (a.get(key), val) for key, val in pins.items() if a.get(key) != val}
        if bad:
            return unsupported(node, "FA3 sparse MLA arguments differ from the GLM-5.3 default path", mismatches=bad)
        for key in ("cu_seqlens_k", "cu_seqlens_k_new", "seqused_q", "kv_batch_idx", "leftpad_k", "rotary_cos", "rotary_sin",
                    "seqlens_rotary", "q_descale", "k_descale", "v_descale"):
            if a.get(key) is not None:
                return unsupported(node, f"FA3 sparse MLA has unsupported argument {key}", value=repr(a.get(key)))
        if k.alloc != v.alloc or k.offset != v.offset + 512 or k.shape[:3] != v.shape[:3] or k.strides[0] != 576 or v.strides[0] != 576:
            return unsupported(node, "FA3 k/v are not adjacent views of 576-word latent-cache rows", k=repr(k), v=repr(v))
        latent = ViewDesc(v.alloc, v.offset, (v.shape[0], 576), (576, 1), "bfloat16", v.device)
        ms = _module_state(ctx, node)
        if isinstance(ms.get("latent"), ViewDesc) and (ms["latent"].alloc, ms["latent"].offset) != (latent.alloc, latent.offset):
            return unsupported(node, "FA3 does not read the latent cache fused_norm_rope wrote", observed=repr(latent), established=repr(ms["latent"]))
        page = a.get("page_table")
        established = ms.get("page_table")
        page_id = (page.alloc, page.offset, page.shape[1], page.strides) if isinstance(page, ViewDesc) and page.rank == 2 else None
        if page_id is None or established is None or page_id != established:
            return unsupported(node, "FA3 page table is not the shared top-k allocation", page_table=repr(page), established=established)
        ns_arg = a.get("num_splits")
        if not isinstance(ns_arg, int) or ns_arg < 0:
            return unsupported(node, "FA3 num_splits is not a nonnegative integer", num_splits=ns_arg)
        valid = [int(position) + 1 for _, position in ctx.start.rows]
        tp = target_of(ctx)[0]
        if int(tp.num_sms) not in record_sms():
            return unsupported(node, f"GLM-5.3 sparse split heuristic is pinned to the record target's "
                                     f"{' or '.join(map(str, record_sms()))}-SM launch", num_sms=tp.num_sms)
        splits = launch_num_splits(valid, int(tp.num_sms), 2048, ns_arg)
        parts: list[Compute] = []
        for i, ((req, position), n, ns) in enumerate(zip(ctx.start.rows, valid, splits)):
            try:
                slots = kv_slot_rows(ctx, req, n, layer=_module(node))
            except GeometryError as e:
                return unsupported(node, str(e), request=req, T=n)
            if slots.most() >= latent.shape[0]:
                return unsupported(node, "a selected latent-cache slot is outside the cache", T=n, cache_slots=latent.shape[0])
            spec = bind(SparseMlaSplit, T=n, NS=ns, NH=NH, DR=DR, DV=DV, BN=SPARSE_MLA_GLM53["BN"],
                        DOT=SPARSE_MLA_GLM53["DOT"], INV=SPARSE_MLA_GLM53["INV"], SCALE=0.0625)
            kernels = ("FlashAttnFwdSm90",) + (("FlashAttnFwdCombine",) if ns > 1 else ())
            parts.append(Compute(spec, 1, (PerRow(_one_row(qv, i)), PerRow(_one_row(q, i)), GatherMany(latent, (slots,))),
                                 (PerRow(_one_row(out, i)),), (node.id,) if not parts else (),
                                 hint=f"{_module(node)}/sparse_mla[t={position},splits={ns}]", kernels=kernels,
                                 attribution=((req, int(position)),), pattern=self.name))
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)


def dsa_patterns() -> list:
    """Patterns in dependency order, before generic transparent handlers; with them vLLM's default Hopper block-FP8 linear op
    (`fp8.DynamicDeepGemmFp8Linear`), which GLM-5.3's attention and dense projections run, and its sm_100 pair (`fp8.PackedFp8GroupQuant`,
    `fp8.DeepGemmMxf8Gemm`)."""
    return [DsaMaskedPrefill(), DsaDensePrefill(), DsaNormRope(), DsaQ(), DsaMqaGather(), DsaMqaAllocation(), DsaTopK(), DsaIndexShare(), DsaSparseMla(),
            DsaQCuteDsl(), DsaTrtllmSparseMla(), DsaConcatQ(), DsaDecodeConcatQuant(),
            DsaFlashMlaDecode(), DynamicDeepGemmFp8Linear(), PackedFp8GroupQuant(), DeepGemmMxf8Gemm(), TpFusedAllReduceRmsNorm(world=8), CudaRmsNorm(), CudaFusedAddRmsNorm(),
            CublasLinear(), MlaAbsorbBmm(), FusedEmbedNorm(), FusedEmbedEhNorm(), FusedEhNorm()]


__all__ = [
    "DsaDensePrefill",
    "DsaMaskedPrefill",
    "DsaMqaAllocation",
    "DsaMqaGather",
    "DsaNormRope",
    "DsaQ",
    "DsaIndexShare",
    "DsaSparseMla",
    "DsaTopK",
    "dsa_patterns",
]
