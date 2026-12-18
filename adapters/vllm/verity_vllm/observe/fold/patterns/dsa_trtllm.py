"""GLM-5.3's DSA decode on the B300's FP8 KV cache (`--kv-cache-dtype fp8`, vLLM d9105ea80's FLASHINFER_MLA_SPARSE), both recorded at
their Python entries (`observer.PY_ENTRY_PATHS`): the CuTe DSL fused_q and FlashInfer's trtllm-gen sparse MLA decode, over the
cache `dsa.DsaNormRope` wrote and the page table `dsa.DsaIndexShare` staged."""

from __future__ import annotations

import math
from dataclasses import dataclass

from verity.circuits.defs import bind

from verity_vllm.definitions.registry import dsa_e4m3
from verity_vllm.definitions.registry.dsa_topk_mask import (
    DsaButterflyRows,
    DsaButterflyRowsPad,
)
from verity_vllm.definitions.registry.sparse_mla_trtllm import ctas_kv
from verity_vllm.engine.profiles.family_facts import PY_ENTRIES
from verity_vllm.observe.events import ViewDesc
from verity_vllm.observe.fold.patterns import draft
from verity_vllm.observe.fold.patterns.dsa_cache import (
    SERVED_Q_SCALE,
    _indexer_launches,
    _module,
    _module_state,
    _root,
    _state,
    mqa_rows,
)
from verity_vllm.observe.fold.patterns.geometry import GeometryError, sub_rows
from verity_vllm.observe.fold.patterns.kv_cache import kv_slot_rows
from verity_vllm.observe.fold.patterns.ops import as_float, bound_args
from verity_vllm.observe.fold.patterns.resolutions import unsupported
from verity_vllm.observe.fold.patterns.rotary import step_positions
from verity_vllm.observe.fold.patterns.target import _targets, target_of
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    Gather,
    GatherMany,
    Group,
    PerRow,
    Pieces,
    Resolution,
    StepContext,
    Unsupported,
    scratch_rows,
)
from verity_vllm.observe.fold.tree import TreeNode
from verity_vllm.program.frontend import dispatch
from verity_vllm.program.frontend.rules.vllm_dsa import long_row_keys

#: the sparse decode's key budget a row (`sparse_mla_top_k`, the page table's width, which `DsaIndexShare` pins)
TOPK = 2048

CUTE_Q_OP = PY_ENTRIES["fused_q"]["op"]
TRTLLM_MLA_OP = "py.trtllm_batch_decode_with_kv_cache_mla.default"


@dataclass
class DsaQCuteDsl:
    """`fused_q_cutedsl`, the `fused_q` cc 10.x runs when it quantizes the MQA query (the FP8 cache), recorded at its Python entry: per
    token `DsaMqaQCuteDsl_v1` into the packed e4m3 MQA query and, on an indexer layer, `DsaIndexerQCuteDsl_v1` into index_q_fp8 and
    index_weights_out, whose views the indexer's logits read (`DsaMqaAllocation`)."""

    name = "dsa.fused_q_cutedsl"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or node.op != CUTE_Q_OP:
            return None
        a = bound_args(node)
        q, cs, nope, out = (a.get(k) for k in ("q_pe", "rope_cache", "ql_nope", "mqa_output"))
        if not (isinstance(q, ViewDesc) and isinstance(cs, ViewDesc) and isinstance(nope, ViewDesc) and isinstance(out, ViewDesc)):
            return unsupported(node, "CuTe DSL fused-q MQA arguments are not bound")
        launch = q.shape[0]
        M = draft.live_rows(ctx, launch)
        if launch != M:     # a padded launch: its leading rows are the step's or the pass's
            q, nope, out = (sub_rows(v, 0, M) for v in (q, nope, out))
        pos = step_positions(node, ctx, a.get("positions"), M)
        if isinstance(pos, Unsupported):
            return pos
        if (q.shape, nope.shape, out.shape) != ((M, 8, 64), (M, 8, 512), (M, 8, 576)) or len(ctx.start.rows) != M \
                or not (q.dtype == nope.dtype == cs.dtype == "bfloat16") or out.dtype != "float8_e4m3fn" or cs.rank != 2 \
                or cs.shape[1] != 64 or a.get("index_rope_interleave") is not True:
            return unsupported(node, "CuTe DSL fused-q views differ from GLM-5.3's bf16 [M,8,64] and [M,8,512] into e4m3 [M,8,576] with "
                               "interleaved index RoPE", q_pe=repr(q), ql_nope=repr(nope), out=repr(out), cs=repr(cs),
                               interleave=a.get("index_rope_interleave"))
        mod = _module(node)
        parts: list[Compute] = [
            Compute(bind(dsa_e4m3.DsaMqaQCuteDsl, NH=8, NOPE=512, R=64, SCALE=SERVED_Q_SCALE), M,
                    (PerRow(nope), PerRow(q), Gather(cs, pos)), (PerRow(out),), (node.id,), hint=f"{mod}/mqa_q",
                    kernels=("FusedQKernel",), attribution=tuple(ctx.start.rows), pattern=self.name, roots=(None, None, _root(ctx, cs)))
        ]
        ms = _module_state(ctx, node)
        ms["mqa_q"] = out
        if a.get("has_indexer") is True:
            iq, ics, iw, iqo, iwo = (a.get(k) for k in ("idx_q", "idx_rope_cache", "idx_weights", "idx_q_fp8", "idx_weights_out"))
            if not all(isinstance(v, ViewDesc) for v in (iq, ics, iw, iqo, iwo)):
                return unsupported(node, "CuTe DSL fused-q indexer arguments are not bound")
            if launch != M and all(v.shape[:1] == (launch,) for v in (iq, iw, iqo, iwo)):
                iq, iw, iqo, iwo = (sub_rows(v, 0, M) for v in (iq, iw, iqo, iwo))
            if iq.shape != (M, 32, 128) or iw.shape != (M, 32) or iqo.shape != (M, 32, 128) or iwo.shape != (M, 32) \
                    or iq.dtype != "bfloat16" or iw.dtype != "bfloat16" or iqo.dtype != "float8_e4m3fn" or iwo.dtype != "float32":
                return unsupported(node, "CuTe DSL index-Q views differ from bf16 [M,32,128] and [M,32] into e4m3 and f32", q=repr(iq),
                                   weights=repr(iw), q_out=repr(iqo), weights_out=repr(iwo))
            ss, hs = as_float(a.get("idx_weights_softmax_scale")), as_float(a.get("idx_weights_head_scale"))
            if ss is None or hs is None or not math.isclose(ss, 128 ** -0.5, rel_tol=1e-15) or not math.isclose(hs, 32 ** -0.5, rel_tol=1e-15):
                return unsupported(node, "index-Q scales differ from D^-0.5 and H^-0.5", softmax_scale=a.get("idx_weights_softmax_scale"),
                                   head_scale=a.get("idx_weights_head_scale"))
            parts.append(Compute(bind(dsa_e4m3.DsaIndexerQCuteDsl, H=32, D=128, ROPE=64), M,
                                 (PerRow(iq), Gather(ics, pos), PerRow(iw)), (PerRow(iqo), PerRow(iwo)), (),
                                 hint=f"{mod}/indexer_q", pattern=self.name, roots=(None, _root(ctx, ics), None)))
            ms.update({"index_q": iqo, "index_weights": iwo, "mqa_after": node.id, "mqa_launches": _indexer_launches(ctx)})
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=mod, pattern=self.name)


#: `flashinfer_mla_sparse.forward_mqa`'s call (vLLM d9105ea80 v1/attention/backends/mla/flashinfer_mla_sparse.py:476-491) as GLM-5.3
#: makes it: the defaults it leaves, a 512-word latent and 64-word rope, no lse
TRTLLM_PINS = {"kv_lora_rank": 512, "qk_rope_head_dim": 64, "sinks": None, "skip_softmax_threshold_scale_factor": None,
               "is_var_seq": True, "uses_shared_paged_kv_idx": True, "lse": None, "return_lse": False, "backend": "auto",
               "cute_dsl_impl": "auto", "kv_scale_format": "auto", "cum_seq_lens_q": None, "max_q_len": None,
               "sparse_mla_top_k_lens": None, "enable_dcp": False}


@dataclass
class DsaTrtllmSparseMla:
    """FlashInfer's trtllm-gen sparse MLA decode, recorded at its Python entry: per query token `SparseMlaE4m3Trtllm_v1` on the FP8
    cache (`sparse_mla_fp8`), else `SparseMlaTrtllm_v1` (`sparse_mla`), over the row's selected latent rows in the selector's
    order, at the launch's CTA bound (`ctas_kv` of its rows) and its bmm1 and bmm2 scales.  Its page table is the conversion's output
    (`DsaIndexShare`), and a row of T <= 2048 keys selects its T keys in position order (`DsaTopKShortRow_v1`); a longer row's are
    the TOPK rows the concentrator lists at the step's settings for it (`long_row_rows`).  A draft pass after the step's first
    selects no keys: its row reads the keys the first pass selected for the row it continues from (`draft.source_row`)."""

    name = "dsa.trtllm_sparse_mla"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or node.op != TRTLLM_MLA_OP:
            return None
        a, outs = bound_args(node), node.output_views()
        q, kv, bt = a.get("query"), a.get("kv_cache"), a.get("block_tables")
        if not (isinstance(q, ViewDesc) and isinstance(kv, ViewDesc) and isinstance(bt, ViewDesc)) or len(outs) != 1:
            return unsupported(node, "trtllm-gen MLA query, cache, page table or output is not bound", outputs=len(outs))
        B, fp8 = q.shape[0], q.dtype == "float8_e4m3fn"
        out, rows = outs[0], ctx.start.rows[:mqa_rows(ctx, B) or 0]     # the step's rows, or its decode rows beside a dense prefill
        if q.shape != (B, 1, 8, 576) or len(rows) != B or out.shape != (B, 1, 8, 512) or out.dtype != "bfloat16" \
                or q.dtype != kv.dtype or q.dtype not in ("float8_e4m3fn", "bfloat16") or q.strides[3] != 1 or out.strides[3] != 1:
            return unsupported(node, "trtllm-gen MLA views differ from one [B,1,8,576] query a step row into bf16 [B,1,8,512] over its "
                               "cache's dtype", query=repr(q), kv_cache=repr(kv), out=repr(out), step_rows=len(ctx.start.rows))
        bad = {k: (a.get(k), v) for k, v in TRTLLM_PINS.items() if a.get(k) != v}
        width = bt.shape[-1] if bt.rank == 3 else None
        if bad or a.get("max_seq_len") != width or a.get("sparse_mla_top_k") != width:
            return unsupported(node, "trtllm-gen MLA arguments differ from GLM-5.3's sparse decode", mismatches=bad,
                               max_seq_len=a.get("max_seq_len"), sparse_mla_top_k=a.get("sparse_mla_top_k"), page_width=width)
        bmm1, bmm2 = as_float(a.get("bmm1_scale")), as_float(a.get("bmm2_scale"))
        if bmm1 is None or bmm2 is None:
            return unsupported(node, "trtllm-gen MLA scales are not static floats", bmm1=repr(a.get("bmm1_scale")),
                               bmm2=repr(a.get("bmm2_scale")))
        if kv.rank != 4 or kv.shape[1] != 1 or kv.shape[3] != 576 or kv.strides[2:] != (576, 1) or kv.strides[0] != kv.shape[2] * 576:
            return unsupported(node, "trtllm-gen MLA cache is not [blocks,1,block,576] row-major", kv_cache=repr(kv))
        latent = ViewDesc(kv.alloc, kv.offset, (kv.shape[0] * kv.shape[2], 576), (576, 1), kv.dtype, kv.device)
        ms = _module_state(ctx, node)
        est = ms.get("latent")
        if isinstance(est, ViewDesc) and (est.alloc, est.offset, est.dtype) != (latent.alloc, latent.offset, latent.dtype):
            return unsupported(node, "trtllm-gen MLA does not read the latent cache fused_norm_rope wrote", observed=repr(latent),
                               established=repr(ms["latent"]))
        page_id = (bt.alloc, bt.offset, width, (bt.strides[0], bt.strides[2])) if bt.rank == 3 and bt.shape[1] == 1 else None
        if page_id is None or page_id != ms.get("page_table"):
            return unsupported(node, "trtllm-gen MLA page table is not the conversion's output", page_table=repr(bt),
                               established=ms.get("page_table"))
        tp = target_of(ctx)[0]
        why = _targets().recognized(tp, "trtllm_gen", "attention.sparse_mla", "fp8_kv" if fp8 else "bf16")
        if why is not None:
            return unsupported(node, why)
        NS = ctas_kv(B, sms=int(tp.num_sms), max_seq_len=width, top_k=width)
        (fn, *_), kernel = dispatch.kernel(dispatch.dispatch(tp.sm_arch, "attention.sparse_mla", "fp8_kv" if fp8 else "bf16", "default"))
        statics = {"NH": q.shape[2], "DR": q.shape[3] - out.shape[3], "DV": out.shape[3], **kernel, "SCALE": bmm1,
                   **({"OSCALE": bmm2} if fp8 else {})}
        if not fp8 and bmm2 != 1.0:
            return unsupported(node, "trtllm-gen MLA on the bf16 cache with an output scale SparseMlaTrtllm_v1 does not take", bmm2=bmm2)
        parts: list[Compute] = []
        for i, (req, position) in enumerate(rows):
            src = draft.source_row(ctx, i)      # a later draft pass's row reads the keys the first selected for the row it continues
            n = int(position) + 1 if src is None else src[1]
            try:
                slots = kv_slot_rows(ctx, req, n, layer=_module(node))
            except GeometryError as e:
                return unsupported(node, str(e), request=req, T=n)
            if slots.most() >= latent.shape[0]:
                return unsupported(node, "a selected latent-cache slot is outside the cache", T=n, cache_slots=latent.shape[0])
            kv: PerRow | GatherMany = GatherMany(latent, (slots,))
            if n > TOPK:
                kept = _state(ctx).get("long_rows", {}).get(i if src is None else src[0])
                if kept is None or kept[0] != long_row_keys(n, TOPK):
                    return unsupported(node, "trtllm-gen MLA row past TOPK keys has no canonical selection of its keys this step "
                                       "(`DsaTopK`'s settings)", position=position, keys=n, TOPK=TOPK)
                at = scratch_rows(latent, node.id, 0, i * TOPK * 576, 1, TOPK * 576, latent.dtype)
                parts.append(long_row_rows(kept, n, kv, at, (node.id,) if not parts else (),
                                           hint=f"{_module(node)}/sparse_mla_rows[t={position}]", attribution=((req, int(position)),),
                                           pattern=self.name))
                kv = PerRow(at)
            qo, oo = q.offset + i * q.strides[0], out.offset + i * out.strides[0]
            qn, qr = (ViewDesc(q.alloc, qo + d, (1, 8, w), (q.strides[0], q.strides[2], 1), q.dtype, q.device) for d, w in ((0, 512), (512, 64)))
            o = ViewDesc(out.alloc, oo, (1, 8, 512), (out.strides[0], out.strides[2], 1), out.dtype, out.device)
            parts.append(Compute(bind(fn, T=min(n, TOPK), NS=NS, **statics), 1, (PerRow(qn), PerRow(qr), kv),
                                 (PerRow(o),), (node.id,) if not parts else (), hint=f"{_module(node)}/sparse_mla[t={position},ctas={NS}]",
                                 kernels=("trtllm_gen_mla",), attribution=((req, int(position)),), pattern=self.name))
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)


def long_row_rows(kept: tuple[int, ViewDesc], n: int, history: GatherMany, at: ViewDesc, consumed: tuple[int, ...],
                  **named) -> Compute:
    """A row of n > TOPK keys' selected rows, in index order, into the fold-private rows ``at``: the concentrator at the step's
    settings for the row (``kept``, `dsa.DsaTopK`'s: its size class N and the settings' bits) over its ``history`` of n rows and
    the class's N - n zero rows, ``DsaButterflyRowsPad_v1{T=n}`` (``DsaButterflyRows_v1`` at n = N), a row's words its cache's."""
    N, sw = kept
    W, E = history.view.shape[1], history.view.bits
    if n == N:
        return Compute(bind(DsaButterflyRows, N=N, K=TOPK, W=W, E=E), 1, (PerRow(sw), history), (PerRow(at),), consumed, **named)
    pad = Pieces(((Const(E, 0, "pad", shared=True, count=(N - n) * W),),))
    return Compute(bind(DsaButterflyRowsPad, T=n, N=N, K=TOPK, W=W, E=E), 1, (PerRow(sw), history, pad), (PerRow(at),), consumed,
                   **named)


__all__ = ["CUTE_Q_OP", "TOPK", "TRTLLM_MLA_OP", "TRTLLM_PINS", "DsaQCuteDsl", "DsaTrtllmSparseMla", "long_row_rows"]
