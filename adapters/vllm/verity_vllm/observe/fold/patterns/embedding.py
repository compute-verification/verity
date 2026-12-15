"""The token embedding patterns: `aten.embedding`, and vLLM's fused gathers with the first layer's RMSNorm and with the MTP draft
layer's eh-norm."""

from __future__ import annotations

from dataclasses import dataclass

from verity.circuits.defs import bind

from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry.dsa_norm import TritonBlockRMSNorm
from verity_vllm.definitions.registry.mtp_draft import MtpEhNorm
from verity_vllm.observe.events import TritonLaunch, ViewDesc
from verity_vllm.observe.fold.patterns import draft
from verity_vllm.observe.fold.patterns.geometry import is_int, is_row_major, sub_rows
from verity_vllm.observe.fold.patterns.ops import (
    as_float,
    base_op,
    bound_args,
    triton_name,
)
from verity_vllm.observe.fold.patterns.resolutions import (
    _fmt,
    attribution_for,
    hint_of,
    unsupported,
)
from verity_vllm.observe.fold.patterns.transparent import SCRATCH_INT_COPIES
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    Group,
    PerRow,
    Pieces,
    Resolution,
    Shared,
    StepContext,
    Unsupported,
    scratch_view,
)
from verity_vllm.observe.fold.tree import TreeNode


@dataclass
class Embedding:
    """`aten.embedding(weight[V,H], indices[M])` → `Compute(Embedding_v1{V,H}, rows=M, (PerRow(input_ids), Shared(table)),
    (PerRow(out),))`.  The token operand is the step's `input_ids` view (whose rows the fold fills from prompt Roots /
    StepLinks at StepStart) — either the indices view itself or, when vLLM converted it (`input_ids.long()`), the
    integer copy's source recorded by `classify_transparent`."""

    name: str = "embedding.aten_embedding"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or base_op(node.op) != "aten.embedding":
            return None
        a = bound_args(node)
        w, idx = a.get("weight", a.get("arg0")), a.get("indices", a.get("arg1"))
        outs = node.output_views()
        if not isinstance(w, ViewDesc) or not isinstance(idx, ViewDesc) or not outs:
            return unsupported(node, "embedding arguments not bound as expected", args={k: _fmt(v) for k, v in a.items()})
        if w.rank != 2 or not is_row_major(w) or w.dtype != "bfloat16":
            return unsupported(node, "embedding table is not a row-major bf16 [V,H] view", weight=repr(w))
        if not is_int(idx) or idx.rank != 1:
            return unsupported(node, "embedding indices are not an integer [M] view", indices=repr(idx))
        V, H = w.shape
        M = idx.shape[0]
        out = outs[0]
        if out.shape != (M, H) or not is_row_major(out) or out.dtype != "bfloat16":
            return unsupported(node, "embedding output is not a row-major bf16 [M,H] view", out=repr(out))
        tok = self._token_view(idx, ctx)
        if isinstance(tok, str):
            return unsupported(node, tok, indices=repr(idx))
        roots = ctx.roots_of(w)
        return Compute(bind(b1.Embedding, V=V, H=H), M, (PerRow(tok), Shared(w)), (PerRow(out),), (node.id,),
                       hint=hint_of(node, roots[0].name if roots else "embedding"), kernels=("indexSelectLargeIndex", "indexSelectSmallIndex", "vectorized_gather_kernel"),  # torch 2.13 index_select fast path [L5 census]
                       attribution=attribution_for(ctx, M, node.phase), pattern=self.name)

    @staticmethod
    def _token_view(idx: ViewDesc, ctx: StepContext) -> ViewDesc | str:
        iv = ctx.start.input_ids_view
        if iv is None:
            return idx
        if idx.alloc == iv.alloc:
            return idx
        copies = ctx.scratch.get(SCRATCH_INT_COPIES, {})
        hit = copies.get(idx.alloc)
        if hit is not None:
            src, dst = hit
            if src.alloc == iv.alloc:
                if src.shape == idx.shape:
                    return src
                if src.rank == 1 and src.shape[0] >= idx.shape[0]:
                    return sub_rows(src, 0, idx.shape[0])
        return "embedding indices are neither the step's input_ids view nor an integer copy of it"


EMBED_NORM_KERNEL = "_fused_embed_norm_kernel"
#: sha256 of vLLM d9105ea80's `_fused_embed_norm_kernel` source (`model_executor/layers/fused_embed_norm.py`)
EMBED_NORM_SRC_SHA = "748bf6cfed34bf1e06db1ea3b7d19501ec8b7965c78e03cb121ec0f1a151355b"


@dataclass
class FusedEmbedNorm:
    """`fused_embed_norm`, the gather vLLM runs when the whole table is on the rank (tensor parallel size 1), with the first layer's
    ``input_layernorm`` under ``HAS_NORM``: `Embedding_v1{V,H}` of the step's input_ids into ``out``, then
    `TritonBlockRMSNorm_v1{N=H, BLOCK, WARPS, EPS}` of each gathered row into ``normed``, BLOCK and WARPS the launch's own."""

    name: str = "embedding.fused_embed_norm"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if not isinstance(node.enter, TritonLaunch) or triton_name(node) != EMBED_NORM_KERNEL:
            return None
        a, c, warps = bound_args(node), node.enter.constexprs, node.enter.num_warps
        if node.enter.src_sha != EMBED_NORM_SRC_SHA:
            return unsupported(node, "fused embed/norm source differs from vLLM d9105ea80's", src_sha=node.enter.src_sha)
        ids, w, out, normed, cw = (a.get(k) for k in ("ids_ptr", "table_ptr", "out_ptr", "normed_ptr", "chain_w_ptr"))
        if not (isinstance(ids, ViewDesc) and isinstance(w, ViewDesc) and isinstance(out, ViewDesc)):
            return unsupported(node, "fused embed/norm ids, table or output is not bound")
        if w.rank != 2 or not is_row_major(w) or w.dtype != "bfloat16" or not is_int(ids) or ids.rank != 1:
            return unsupported(node, "fused embed/norm takes a row-major bf16 [V,H] table and integer [M] ids", table=repr(w), ids=repr(ids))
        (V, H), M = w.shape, ids.shape[0]
        BLOCK = c.get("BLOCK")
        if c.get("H") != H or a.get("table_stride_0") != H or 1 << (H - 1).bit_length() != BLOCK or out.shape != (M, H) \
                or not is_row_major(out) or out.dtype != "bfloat16":
            return unsupported(node, "fused embed/norm launch differs from its [M,H] gather of the table", H=c.get("H"), BLOCK=BLOCK,
                               table=repr(w), out=repr(out))
        tok = Embedding._token_view(ids, ctx)
        if isinstance(tok, str):
            return unsupported(node, tok, indices=repr(ids))
        roots = ctx.roots_of(w)
        hint = hint_of(node, roots[0].name if roots else "embedding")
        rows = attribution_for(ctx, M, node.phase)
        gather = Compute(bind(b1.Embedding, V=V, H=H), M, (PerRow(tok), Shared(w)), (PerRow(out),), (node.id,), hint=hint,
                         kernels=(EMBED_NORM_KERNEL,), attribution=rows, pattern=self.name)
        if c.get("HAS_NORM") is not True:
            return gather
        eps = as_float(a.get("eps"))
        if not (isinstance(normed, ViewDesc) and isinstance(cw, ViewDesc)) or eps is None or normed.shape != (M, H) \
                or not is_row_major(normed) or normed.dtype != "bfloat16" or cw.shape != (H,) or cw.dtype != "bfloat16":
            return unsupported(node, "fused embed/norm's norm is not a bf16 [M,H] row under a bf16 [H] weight and a static eps",
                               normed=repr(normed), weight=repr(cw), eps=repr(a.get("eps")))
        try:
            spec = bind(TritonBlockRMSNorm, N=H, BLOCK=BLOCK, WARPS=warps, EPS=eps)
        except ValueError as e:
            return unsupported(node, str(e))
        norm = Compute(spec, M, (PerRow(out), Shared(cw)), (PerRow(normed),), (), hint=f"{hint}/input_layernorm",
                       kernels=(EMBED_NORM_KERNEL,), attribution=rows, pattern=self.name)
        return Group((gather, norm), (node.id,), hint=hint, pattern=self.name)


EMBED_EH_NORM_KERNEL = "_fused_embed_eh_norm_kernel"
#: sha256 of vLLM d9105ea80's `_fused_embed_eh_norm_kernel` source (`model_executor/layers/fused_embed_norm.py`)
EMBED_EH_NORM_SRC_SHA = "f59867d9251debdb1b0c56b7fe5c8b3b4d3cd001ce484a15d44085d9b7274996"


@dataclass
class FusedEmbedEhNorm:
    """`fused_embed_eh_norm`, the MTP draft layer's input when the whole table is on the rank (tensor parallel size 1): one program
    a token, `_fused_eh_norm_kernel`'s body with the embedding row loaded from ``table[ids]`` instead of a gathered buffer, so
    `Embedding_v1{V,H}` of the drafter's ids into a fold-private row, then `mtp_draft.MtpEhNorm_v1{H, BLOCK, WARPS, EPS}` of
    (position, that row, the previous hidden row, enorm, hnorm) into ``out``.  It is each draft pass's first launch (`draft.begin_pass`):
    the first pass runs over the step's rows at the step's public positions, its ids read through memory (the drafter's own
    buffer); a later pass over one row a request, at the positions the step's sample states, its ids the pass before it's."""

    name: str = "embedding.fused_embed_eh_norm"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if not isinstance(node.enter, TritonLaunch) or triton_name(node) != EMBED_EH_NORM_KERNEL:
            return None
        if node.enter.src_sha != EMBED_EH_NORM_SRC_SHA:
            return unsupported(node, "fused embed/eh-norm source differs from vLLM d9105ea80's", src_sha=node.enter.src_sha)
        a, c = bound_args(node), node.enter.constexprs
        ids, w, prev, ew, hw, out = (a.get(k) for k in ("ids_ptr", "table_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr", "out_ptr"))
        if not all(isinstance(v, ViewDesc) for v in (ids, w, prev, ew, hw, out)):
            return unsupported(node, "fused embed/eh-norm ids, table, previous hidden, weights or output is not bound")
        if w.rank != 2 or not is_row_major(w) or w.dtype != "bfloat16" or not is_int(ids) or ids.rank != 1:
            return unsupported(node, "fused embed/eh-norm takes a row-major bf16 [V,H] table and integer [M] ids", table=repr(w), ids=repr(ids))
        (V, H), M, BLOCK, eps = w.shape, ids.shape[0], c.get("BLOCK"), as_float(a.get("eps"))
        if c.get("H") != H or a.get("table_stride") != H or 1 << (H - 1).bit_length() != BLOCK or eps is None \
                or a.get("out_stride") != 2 * H or out.shape[0] < M or out.shape[1:] != (2 * H,) or out.dtype != "bfloat16" \
                or prev.shape[0] < M or prev.shape[1:] != (H,) or prev.dtype != "bfloat16" or prev.strides[1:] != (1,) \
                or any(x.shape != (H,) or x.dtype != "bfloat16" for x in (ew, hw)):
            return unsupported(node, "fused embed/eh-norm launch differs from its [M,2H] row of bf16 [M,H] inputs", H=c.get("H"),
                               BLOCK=BLOCK, eps=repr(a.get("eps")), table=repr(w), prev=repr(prev), out=repr(out))
        live = draft.begin_pass(node, ctx, M)
        if isinstance(live, Unsupported):
            return live
        positions = tuple(int(p) for p in ctx.start.positions or ())
        if len(positions) != live:
            return unsupported(node, "a draft pass's rows differ from its positions", rows=live, positions=len(positions))
        drafted = draft.token_ids(ctx) if draft.passes(ctx) > 1 else None
        try:
            spec = bind(MtpEhNorm, H=H, BLOCK=BLOCK, WARPS=node.enter.num_warps, EPS=eps)
        except ValueError as e:
            return unsupported(node, str(e))
        if draft.passes(ctx) == 1:
            tok = Embedding._token_view(ids, ctx)
            tok = ids if isinstance(tok, str) else tok
        else:
            # a later pass's ids are the ids the pass before it selected, read where its token select wrote them
            tok = sub_rows(ids, 0, live) if drafted is None or drafted.numel != live else \
                ViewDesc(drafted.alloc, drafted.offset, (live,), (drafted.strides[0] if drafted.strides else 1,), drafted.dtype,
                         drafted.device)
        M = live
        e = ViewDesc(scratch_view(w, node.id, 0, 1).alloc, 0, (M, H), (H, 1), "bfloat16", w.device)
        roots = ctx.roots_of(w)
        hint = hint_of(node, roots[0].name if roots else "embedding")
        rows = attribution_for(ctx, M, node.phase)
        gather = Compute(bind(b1.Embedding, V=V, H=H), M, (PerRow(tok), Shared(w)), (PerRow(e),), (), hint=hint,
                         kernels=(EMBED_EH_NORM_KERNEL,), attribution=rows, pattern=self.name)
        norm = Compute(spec, M, (Pieces(tuple((Const(64, p & (1 << 64) - 1, "pos", shared=True),) for p in positions)), PerRow(e),
                                 PerRow(sub_rows(prev, 0, M)), Shared(ew), Shared(hw)),
                       (PerRow(sub_rows(out, 0, M)),), (), hint=f"{hint}/eh_norm", kernels=(EMBED_EH_NORM_KERNEL,),
                       attribution=rows, pattern=self.name)
        return Group((gather, norm), (node.id,), hint=hint, pattern=self.name)
