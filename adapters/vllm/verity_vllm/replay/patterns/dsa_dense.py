"""GLM-5.3's dense MHA prefill (a chunk whose rows each see at most TOPK keys) as vLLM d9105ea80's ``forward_mha`` runs it on a
target whose ``dense_mha_prefill`` is TRT-LLM-gen's ragged MHA (`dispatch.ROWS`): q's rope half rotated in place by
``rotary_embedding`` (GPT-J) and concatenated, the new rows' `RaggedMhaTrtllm_v1` per token, and with context in the step the
context's rows read back from the FP8 cache (`Fp8KvDequantRow_v1`), its ragged call and ``merge_attn_states``, one
`RaggedMhaContextTrtllm_v1` per token at the merge.  The ragged calls are recorded at their Python entry
(`observer.PY_ENTRY_PATHS`); the two of a step with context and the ``log2_lse_to_ln`` multiplies only stage what the merge reads, the
context's call copying its k and v into fold-private storage, since vLLM frees them before the merge."""

from __future__ import annotations

import math
from dataclasses import dataclass

from verity.circuits.defs import bind

from op_circuits.registry.boolean_rope import RoPEHeadGptJV2
from op_circuits.registry.fp8_static import Fp8KvDequantRow
from verity_vllm.models.family_facts import PY_ENTRIES
from verity_vllm.replay.events import ViewDesc
from verity_vllm.replay.patterns import draft
from verity_vllm.replay.patterns.dsa_cache import (
    _module,
    _module_state,
    _root,
    _state,
)
from verity_vllm.replay.patterns.geometry import GeometryError, sub_rows
from verity_vllm.replay.patterns.kv_cache import kv_slots
from verity_vllm.replay.patterns.ops import as_float, bound_args, op_name
from verity_vllm.replay.patterns.resolutions import unsupported
from verity_vllm.replay.patterns.target import _targets, target_of
from verity_vllm.replay.fold.prefix_rows import PrefixRows, RowTable
from verity_vllm.replay.fold.resolver import (
    Compute,
    Gather,
    GatherMany,
    Group,
    PerRow,
    Resolution,
    Shared,
    StepContext,
    Transparent,
    Unsupported,
    scratch_view,
)
from verity_vllm.replay.fold.tree import TreeNode
from verity_vllm.dispatch import dispatch
from verity_vllm.dispatch.dsa import DENSE_PREFILL_TRTLLM, SPARSE_MLA_TRTLLM

#: the launches of the dense prefill in an attention module, after its first (`rotary_embedding`)
DENSE_PREFILL_OPS = ("cat", "mul", "gather_and_maybe_dequant_cache", "merge_attn_states")
RAGGED_OP = PY_ENTRIES["dense_mha_prefill"]["op"]
#: `log2_lse_to_ln`'s factor, the f32 the multiply reads
LN2 = 0.6931471805599453
NH, DN, DR, DV = (DENSE_PREFILL_TRTLLM[k] for k in ("NH", "DN", "DR", "DV"))
KVL = SPARSE_MLA_TRTLLM["DV"]
SCALE = (DN + DR) ** -0.5


def _served(ctx: StepContext, scale: float, operation: str = "attention.dense_prefill") -> tuple[tuple, dict]:
    """The record target's two Definitions of `operation` (the new rows' call, the merged context call) and their statics."""
    fns, kernel = dispatch.kernel(dispatch.dispatch(target_of(ctx)[0].sm_arch, operation, "bf16", "default"))
    return fns, {"NH": NH, "DN": DN, "DR": DR, "DV": DV, **kernel, "SCALE": scale}


def _row(v: ViewDesc, i: int, shape: tuple[int, ...]) -> ViewDesc:
    return ViewDesc(v.alloc, v.offset + i * v.strides[0], shape, v.strides[1:], v.dtype, v.device)


def _first(v: ViewDesc, n: int) -> ViewDesc:
    return ViewDesc(v.alloc, v.offset, (n, *v.shape[1:]), v.strides, v.dtype, v.device)


def _prefill(node: TreeNode, ctx: StepContext, M: int) -> list[tuple[str, int, int]] | Unsupported:
    """The step's last M rows as prefill requests: (request, first q row, rows), each request's rows consecutive positions."""
    rows = ctx.start.rows
    if not 0 < M <= len(rows):
        return unsupported(node, "dense prefill rows are not rows of the step", rows=M, step_rows=len(rows))
    out: list[tuple[str, int, int]] = []
    for i, (req, pos) in enumerate(rows[len(rows) - M:]):
        if out and out[-1][0] == req:
            if int(pos) != int(rows[len(rows) - M + out[-1][1]][1]) + out[-1][2]:
                return unsupported(node, "a dense prefill request's positions are not consecutive", request=req)
            out[-1] = (req, out[-1][1], out[-1][2] + 1)
        else:
            out.append((req, i, 1))
    return out


@dataclass
class DsaDensePrefill:
    """The dense MHA prefill of the module whose ``rotary_embedding`` (GPT-J) the step ran, the MLA attention's q_pe (the indexer's
    rotations run inside its fused kernels, so no other DSA launch is a GPT-J ``rotary_embedding``): bound where the target's
    ``dense_mha_prefill`` is ``trtllm_ragged``, else each of its launches refused by this name with the target's reason.  The
    rotation and the concatenation run over the launch's rows, the step's and at a graph's size its padding (`draft.live_rows`);
    the ragged calls over the step's last rows, the prefill's.  The draft layer's launches carry no module but its rotation's, so a
    draft pass's are one module's, from its rotation to the call that writes its output."""

    name = "dsa.dense_prefill"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton:
            return None
        name, attn = op_name(node.op), "" if draft.passes(ctx) else _module(node).removesuffix(".rotary_emb")
        dense = _state(ctx).setdefault("dense_prefill", {})
        if name == "rotary_embedding" and bound_args(node).get("is_neox") is False:
            dense[attn] = {}
        elif (node.op != RAGGED_OP and name not in DENSE_PREFILL_OPS) or attn not in dense or dense[attn].get("done"):
            return None
        why = _targets().recognized(target_of(ctx)[0], "trtllm_ragged", "attention.dense_prefill", "bf16")
        if why is not None:
            return unsupported(node, f"MLA dense prefill (a chunk of rows of at most TOPK keys): {why}", op=name)
        st = dense[attn]
        if name == "rotary_embedding":
            return self._rotary(node, ctx, st)
        if name == "cat":
            return self._cat(node, st)
        if node.op == RAGGED_OP:
            return self._ragged(node, ctx, st)
        if name == "mul":
            return self._lse(node, st)
        if name == "gather_and_maybe_dequant_cache":
            return self._gather(node, ctx, st)
        return self._merge(node, ctx, st)

    def _rotary(self, node: TreeNode, ctx: StepContext, st: dict) -> Resolution:
        """`RoPEHeadGptJ_v2{64}` on each of q_pe's heads in place, at the prefill rows' positions."""
        a = bound_args(node)
        q, cs, k = a.get("query", a.get("arg1")), a.get("cos_sin_cache", a.get("arg4")), a.get("key", a.get("arg2"))
        if not isinstance(q, ViewDesc) or not isinstance(cs, ViewDesc) or k is not None or a.get("head_size", a.get("arg3")) != DR:
            return unsupported(node, "dense prefill rotary is not q_pe alone at head size 64", q=repr(q), key=repr(k), cs=repr(cs))
        if q.rank != 3 or q.shape[1:] != (NH, DR) or q.dtype != "bfloat16" or q.strides[2] != 1 or cs.rank != 2 or cs.shape[1] != DR:
            return unsupported(node, "dense prefill q_pe is not bf16 [M,8,64] over a [P,64] table", q=repr(q), cs=repr(cs))
        M = draft.live_rows(ctx, q.shape[0])
        if len(ctx.start.rows) != M:
            return unsupported(node, "dense prefill rotary does not run over the step's rows", rows=q.shape[0], step_rows=len(ctx.start.rows))
        q = sub_rows(q, 0, M)
        pos = tuple(int(p) for _r, p in ctx.start.rows)
        if any(p >= cs.shape[0] for p in pos):
            return unsupported(node, "a position is outside the GPT-J rotary table", table_rows=cs.shape[0])
        st.update(rows=M)
        fn = bind(RoPEHeadGptJV2, D=DR)
        parts = tuple(Compute(fn, M, (PerRow(v := ViewDesc(q.alloc, q.offset + h * q.strides[1], (M, DR), (q.strides[0], 1), q.dtype,
                                                            q.device)), Gather(cs, pos)), (PerRow(v),), (node.id,) if h == 0 else (),
                              hint=f"{_module(node)}/q_pe[h={h}]", kernels=("rotary_embedding_kernel",),
                              attribution=tuple(ctx.start.rows), pattern=self.name, roots=(None, _root(ctx, cs)))
                      for h in range(NH))
        return Group(parts, tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)

    def _cat(self, node: TreeNode, st: dict) -> Resolution:
        """q = [q_nope | q_pe]: two moves into the concatenation."""
        args, outs = node.args, node.output_views()
        parts_in = args[0] if args and isinstance(args[0], list) else None
        if not parts_in or len(parts_in) != 2 or len(outs) != 1 or not all(isinstance(v, ViewDesc) for v in parts_in):
            return unsupported(node, "dense prefill cat is not of two views into one")
        nope, rope, out = *parts_in, outs[0]
        M = out.shape[0]
        if (nope.shape, rope.shape, out.shape) != ((M, NH, DN), (M, NH, DR), (M, NH, DN + DR)) or not (nope.dtype == rope.dtype == out.dtype):
            return unsupported(node, "dense prefill cat is not [M,8,192] and [M,8,64] into [M,8,256]", nope=repr(nope), rope=repr(rope),
                               out=repr(out))
        lo = ViewDesc(out.alloc, out.offset, nope.shape, out.strides, out.dtype, out.device)
        hi = ViewDesc(out.alloc, out.offset + DN, rope.shape, out.strides, out.dtype, out.device)
        st["q"] = out
        return Group((Transparent("move", (node.id,), src=PerRow(nope), dst=PerRow(lo), rows=M, hint=f"{_module(node)}/q_nope"),
                      Transparent("move", (), src=PerRow(rope), dst=PerRow(hi), rows=M, hint=f"{_module(node)}/q_pe")),
                     tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)

    def _ragged(self, node: TreeNode, ctx: StepContext, st: dict) -> Resolution:
        """The new rows' call without lse: `RaggedMhaTrtllm_v1{T}` per token over its request's first T new rows.  With lse (a
        step with context) and the context's call, the operands are staged for the merge."""
        a, outs = bound_args(node), node.output_views()
        q, k, v = a.get("query"), a.get("key"), a.get("value")
        if not all(isinstance(x, ViewDesc) for x in (q, k, v)) or not outs or "rows" not in st:
            return unsupported(node, "ragged MHA query, key, value or output is not bound, or no rotary staged its rows")
        scale = as_float(a.get("bmm1_scale"))
        pins = {"bmm2_scale": 1.0, "o_sf_scale": 1.0, "window_left": -1, "attention_sinks": None, "lse": None,
                "skip_softmax_threshold_scale_factor": None, "backend": "trtllm-gen", "sage_attn_sfs": [None] * 4,
                "use_fp16_softmax": None, "uses_spcompress": None}
        bad = {n: (a.get(n), want) for n, want in pins.items() if a.get(n) != want}
        if bad or scale is None or not math.isclose(scale, SCALE, rel_tol=1e-12):
            return unsupported(node, "ragged MHA arguments differ from GLM-5.3's dense prefill", mismatches=bad, bmm1_scale=scale)
        M, causal, lse = q.shape[0], a.get("is_causal"), a.get("return_lse")
        if q.shape != (M, NH, DN + DR) or v.shape[1:] != (NH, DV) or k.shape[1:] != (NH, DN + DR) or q.dtype != "bfloat16":
            return unsupported(node, "ragged MHA views differ from bf16 q [M,8,256], k [N,8,256] and v [N,8,256]", q=repr(q), k=repr(k),
                               v=repr(v))
        cat = st.get("q")
        if cat is None or (q.alloc, q.strides) != (cat.alloc, cat.strides) or q.offset != cat.offset + (st["rows"] - M) * cat.strides[0]:
            return unsupported(node, "ragged MHA does not read the step's last rows of the concatenated q", q=repr(q), staged=repr(cat),
                               step_rows=st["rows"])
        if "reqs" not in st:
            reqs = _prefill(node, ctx, M)
            if isinstance(reqs, Unsupported):
                return reqs
            st.update(reqs=reqs, M=M, mha_q=q)
        elif st["M"] != M:
            return unsupported(node, "the dense prefill's ragged calls differ in their rows", rows=M, staged=st["M"])
        if causal is True and lse is False:
            out = outs[0]
            (ragged, _), statics = _served(ctx, scale)
            parts = []
            for req, r0, n in st["reqs"]:
                table = RowTable(range(n))
                for j in range(n):
                    parts.append(Compute(bind(ragged, T=j + 1, LSE=False, **statics), 1,
                                         (Shared(_row(q, r0 + j, (NH, DN + DR))), _keys(_row_block(k, r0), j + 1, table),
                                          _keys(_row_block(v, r0), j + 1, table)),
                                         (Shared(_row(out, r0 + j, (NH, DV))),), (node.id,) if not parts else (),
                                         hint=f"{_module(node)}/dense_mha[T={j + 1}]", kernels=dispatch.SYMBOLS["trtllm_ragged"],
                                         attribution=((req, int(ctx.start.rows[len(ctx.start.rows) - M + r0 + j][1])),),
                                         pattern=self.name))
            st["done"] = True
            return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)
        if lse is not True or len(outs) != 2:
            return unsupported(node, "ragged MHA with context returns no lse", is_causal=causal, return_lse=lse)
        if causal is True:
            st["new"] = {"k": k, "v": v, "out": outs[0], "lse": outs[1]}
            return Transparent("noop", tuple(sorted(node.ids())), hint=f"{_module(node)}/dense_mha staged for the merge", pattern=self.name)
        # vLLM frees the context's k and v before the merge reads them: they are read here, into fold-private storage
        ck, cv = (_private(x, node.id, i) for i, x in enumerate((k, v)))
        st["ctx"] = {"k": ck, "v": cv, "out": outs[0], "lse": outs[1]}
        return Group(tuple(Transparent("move", (node.id,) if i == 0 else (), src=Shared(x), dst=Shared(p), hint=f"{_module(node)}/context_{n}",
                                       pattern=self.name) for i, (n, x, p) in enumerate((("k", k, ck), ("v", v, cv)))),
                     tuple(sorted(node.ids())), hint=f"{_module(node)}/dense_mha_context staged for the merge", pattern=self.name)

    def _lse(self, node: TreeNode, st: dict) -> Resolution:
        """`log2_lse_to_ln` of a staged lse: the merge reads its product, which the Context Definition computes."""
        args, outs = node.args, node.output_views()
        x = args[0] if args else None
        which = [w for w in ("new", "ctx") if isinstance(x, ViewDesc) and w in st and st[w]["lse"].alloc == x.alloc]
        if len(which) != 1 or len(args) < 2 or as_float(args[1]) != LN2 or len(outs) != 1:
            return unsupported(node, "dense prefill multiply is not log2_lse_to_ln of a staged lse", x=repr(x))
        st[which[0]]["lse_ln"] = outs[0]
        return Transparent("noop", tuple(sorted(node.ids())), hint=f"{_module(node)}/lse_ln[{which[0]}]", pattern=self.name)

    def _gather(self, node: TreeNode, ctx: StepContext, st: dict) -> Resolution:
        """The context's rows read back from the fp8 cache under the layer's k_scale: `Fp8KvDequantRow_v1{576}` a context token."""
        a = bound_args(node)
        dst, scale = a.get("dst"), a.get("scale")
        latent = _module_state(ctx, node).get("latent")
        if not (isinstance(dst, ViewDesc) and isinstance(scale, ViewDesc) and isinstance(latent, ViewDesc)) or "reqs" not in st:
            return unsupported(node, "context gather destination, scale or the fp8 cache fused_norm_rope wrote is not bound")
        if a.get("kv_cache_dtype") != "fp8" or scale.dtype != "float32" or scale.numel != 1 or dst.dtype != "bfloat16" \
                or dst.rank != 2 or dst.shape[1] != KVL + DR or latent.dtype != "float8_e4m3fn":
            return unsupported(node, "context gather is not the fp8 cache into bf16 [N,576] under one f32 scale", dst=repr(dst),
                               scale=repr(scale), dtype=a.get("kv_cache_dtype"))
        Cs = [int(ctx.start.rows[len(ctx.start.rows) - st["M"] + r0][1]) for _req, r0, _n in st["reqs"]]
        if min(Cs) < 1:
            return unsupported(node, "a request without context in a dense prefill step with context", context=Cs)
        C = sum(Cs)
        if a.get("num_tokens") != C:
            return unsupported(node, "context gather rows are not each request's positions before its chunk, in request order",
                               num_tokens=a.get("num_tokens"), context=Cs)
        slots: list[int] = []
        try:
            for (req, _r0, _n), c in zip(st["reqs"], Cs):
                slots += kv_slots(ctx, req, c, layer=_module(node))
        except GeometryError as e:
            return unsupported(node, str(e))
        st["C"] = Cs
        return Compute(bind(Fp8KvDequantRow, N=KVL + DR), C, (Gather(latent, tuple(slots)), Shared(scale)), (PerRow(_first(dst, C)),),
                       tuple(sorted(node.ids())), hint=f"{_module(node)}/context_rows", kernels=("gather_and_maybe_dequant_cache",),
                       pattern=self.name, roots=(None, _root(ctx, scale)))

    def _merge(self, node: TreeNode, ctx: StepContext, st: dict) -> Resolution:
        """`RaggedMhaContextTrtllm_v1{C, T}` per token of the chunk: its heads over the context and over its first T new rows,
        merged, into the merge's output."""
        a = bound_args(node)
        out, po, pl, so, sl = (a.get(n, a.get(f"arg{i}")) for i, n in ((0, "output"), (2, "prefix_output"), (3, "prefix_lse"),
                                                                     (4, "suffix_output"), (5, "suffix_lse")))
        new, ctx_ = st.get("new"), st.get("ctx")
        if not (new and ctx_ and "C" in st and all(isinstance(x, ViewDesc) for x in (out, po, pl, so, sl))):
            return unsupported(node, "merge_attn_states without both staged ragged calls and the context rows")
        if a.get("output_lse", a.get("arg1")) is not None or "lse_ln" not in ctx_ or "lse_ln" not in new \
                or (po.alloc, so.alloc, pl.alloc, sl.alloc) != (ctx_["out"].alloc, new["out"].alloc, ctx_["lse_ln"].alloc, new["lse_ln"].alloc):
            return unsupported(node, "merge_attn_states does not read the staged partials and their ln lse", prefix=repr(po), suffix=repr(so))
        M, Cs, q = st["M"], st["C"], st["mha_q"]
        if out.shape != (M, NH, DV) or out.dtype != "bfloat16" or ctx_["k"].shape[0] != sum(Cs) or ctx_["v"].shape[0] != sum(Cs):
            return unsupported(node, "merge output or context k / v rows differ from the chunk and its context", out=repr(out), C=Cs)
        (_, context), statics = _served(ctx, SCALE)
        parts: list[Compute] = []
        c0 = 0
        for (req, r0, n), C in zip(st["reqs"], Cs):
            ck, cv = (_keys(_row_block(ctx_[x], c0), C, RowTable(range(C))) for x in ("k", "v"))
            table = RowTable(range(n))
            parts += [Compute(bind(context, C=C, T=j + 1, **statics), 1,
                              (Shared(_row(q, r0 + j, (NH, DN + DR))), ck, cv,
                               _keys(_row_block(new["k"], r0), j + 1, table), _keys(_row_block(new["v"], r0), j + 1, table)),
                              (Shared(_row(out, r0 + j, (NH, DV))),), (node.id,) if not parts else (),
                              hint=f"{_module(node)}/dense_mha_context[C={C},T={j + 1}]",
                              kernels=(*dispatch.SYMBOLS["trtllm_ragged"], "merge_attn_states_kernel"), attribution=((req, C + j),), pattern=self.name)
                      for j in range(n)]
            c0 += C
        st["done"] = True
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)


def _keys(v: ViewDesc, n: int, table: RowTable) -> GatherMany:
    """The first ``n`` rows of ``v``, a prefix of ``table``: a request's rows read prefixes of one table, which costs its keys once."""
    return GatherMany(v, (PrefixRows(table, n),))


def _private(v: ViewDesc, event: int, k: int) -> ViewDesc:
    """A row-major view of ``v``'s shape and dtype in fold-private storage, the ``k``-th of event ``event`` (`scratch_view`)."""
    strides = tuple(math.prod(v.shape[i + 1:]) for i in range(v.rank))
    return ViewDesc(scratch_view(v, event, k, 1).alloc, 0, v.shape, strides, v.dtype, v.device)


def _row_block(v: ViewDesc, r0: int) -> ViewDesc:
    return ViewDesc(v.alloc, v.offset + r0 * v.strides[0], (v.shape[0] - r0, *v.shape[1:]), v.strides, v.dtype, v.device)


__all__ = ["DENSE_PREFILL_OPS", "RAGGED_OP", "DsaDensePrefill"]
