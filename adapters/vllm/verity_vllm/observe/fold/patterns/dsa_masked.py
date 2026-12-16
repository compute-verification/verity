"""GLM-5.3's masked MHA prefill (a chunk with a row past TOPK keys that vLLM d9105ea80's ``_use_masked_mha`` admits) as
``SparseMLACommonImpl.forward_mha`` runs it on a target whose ``masked_mha_prefill`` is FA4's masked forward
(`GemmTarget.kernels`): after the q the dense prefill's rotation and concatenation stage (`dsa_dense.DsaDensePrefill`), each new
row one `MaskedMhaFa4_v1` over its request's first T new rows and its top-k set as bits, and with context in the step the
context's rows read back from the FP8 cache (`dsa_dense`'s gather), its non-causal call and ``merge_attn_states``, one
`MaskedMhaContextFa4_v1` per row at the merge.  The kernel and the mask's build are recorded at their Python entries
(`observer.PY_ENTRY_PATHS`).

A row's mask is its top-k set: every key for a row of at most TOPK keys, and past them the bits `dsa.DsaTopK` keeps for the
row beside its indices (``DsaTopKMask_v1`` of its logits at its size class), of which the row reads its first keys.  The words
vLLM scatters the indices into are not read: the build, and the key start vLLM writes into them, are moves of nothing.  A
row's keys are prefixes of one table a request (`PrefixRows`), so a chunk's rows cost its keys once.  Refused by name: a step
whose context is read in more than one chunk, and one whose prefills are not all with or all without context."""

from __future__ import annotations

import math
from dataclasses import dataclass

from verity.circuits.defs import bind

from verity_vllm.definitions.registry.masked_mha_fa4 import (
    MASKED_MHA_FA4_GLM53,
    MaskedMhaContextFa4,
    MaskedMhaFa4,
)
from verity_vllm.engine.profiles.family_facts import PY_ENTRIES
from verity_vllm.observe.events import ViewDesc
from verity_vllm.observe.fold.patterns import draft
from verity_vllm.observe.fold.patterns.dsa_cache import _module, _state
from verity_vllm.observe.fold.patterns.dsa_dense import (
    DN,
    DR,
    DV,
    NH,
    _prefill,
    _private,
    _row,
    _row_block,
)
from verity_vllm.observe.fold.patterns.ops import as_float, bound_args, op_name
from verity_vllm.observe.fold.patterns.resolutions import unsupported
from verity_vllm.observe.fold.patterns.target import _targets, target_of
from verity_vllm.observe.fold.prefix_rows import PrefixRows, RowTable
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    GatherMany,
    Group,
    Pieces,
    Resolution,
    Shared,
    StepContext,
    Transparent,
    Unsupported,
)
from verity_vllm.observe.fold.tree import TreeNode
from verity_vllm.program.frontend.rules.vllm_dsa import long_row_keys

MASKED_OP = PY_ENTRIES["masked_mha_prefill"]["op"]
TOPK_MASK_OP = PY_ENTRIES["topk_mask"]["op"]
TOPK = 2048
KERNEL = "sm100_hd256_2cta_fmha_forward"


def _keys(v: ViewDesc, n: int, table: RowTable) -> GatherMany:
    """The first ``n`` rows of ``v``, a request's keys in position order, as a prefix of the request's ``table``."""
    return GatherMany(v, (PrefixRows(table, n),))


@dataclass
class DsaMaskedPrefill:
    """The masked MHA prefill of a module whose q `dsa_dense.DsaDensePrefill` staged: bound where the target's
    ``masked_mha_prefill`` is ``fa4_masked``, else its launches refused by this name with the target's reason.  It is asked
    before the dense prefill, whose launches it leaves to it: a module's are this one's from the mask's build or the kernel's
    first call."""

    name = "dsa.masked_prefill"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton:
            return None
        name, attn = op_name(node.op), "" if draft.passes(ctx) else _module(node).removesuffix(".rotary_emb")
        st = _state(ctx).get("dense_prefill", {}).get(attn)
        if st is None or st.get("done"):
            return None
        mine = node.op in (MASKED_OP, TOPK_MASK_OP)
        if not mine and not (st.get("masked") and name in ("copy_", "gather_and_maybe_dequant_cache", "merge_attn_states")):
            return None
        why = _targets().kernel_refusal(target_of(ctx)[0], "masked_mha_prefill", "fa4_masked")
        if why is not None:
            return unsupported(node, f"MLA masked prefill (a chunk with a row past TOPK keys): {why}", op=name)
        if node.op == TOPK_MASK_OP:
            return self._mask_build(node, st)
        if node.op == MASKED_OP:
            return self._kernel(node, ctx, st)
        if name == "copy_":
            return self._key_starts(node, st)
        if name == "merge_attn_states":
            return self._merge(node, ctx, st)
        return None     # the context's rows read back: the dense prefill's gather, which reads the requests staged here

    def _mask_build(self, node: TreeNode, st: dict) -> Resolution:
        """vLLM's scatter of the rows' top-k indices into bit-packed words: no Call reads the words (the module's docstring)."""
        out = bound_args(node).get("out")
        if not isinstance(out, ViewDesc):
            return unsupported(node, "the top-k mask's words are not a bound view", out=repr(out))
        st.setdefault("masked", {})["words"] = out.alloc
        return Transparent("noop", tuple(sorted(node.ids())), hint=f"{_module(node)}/topk_mask words, which no Call reads",
                           pattern=self.name)

    def _key_starts(self, node: TreeNode, st: dict) -> Resolution | None:
        """The key start vLLM writes into the mask's reserved word (``dense_mask[:, 0, -1].copy_(key_starts)``)."""
        dst = node.args[0] if node.args else None
        if not isinstance(dst, ViewDesc) or dst.alloc != st["masked"].get("words"):
            return None
        return Transparent("noop", tuple(sorted(node.ids())), hint=f"{_module(node)}/topk_mask key start", pattern=self.name)

    def _kernel(self, node: TreeNode, ctx: StepContext, st: dict) -> Resolution:
        """The new rows' causal call without lse: `MaskedMhaFa4_v1{T}` per row over its request's first T new rows.  With lse
        (a step with context) and the context's non-causal call, the operands are staged for the merge."""
        a, outs = bound_args(node), node.output_views()
        q, k, v = a.get("q"), a.get("k"), a.get("v")
        if not all(isinstance(x, ViewDesc) for x in (q, k, v)) or not outs or "rows" not in st:
            return unsupported(node, "masked MHA q, k, v or output is not bound, or no rotary staged its rows")
        scale, aux = as_float(a.get("softmax_scale")), a.get("aux_tensors")
        pins = {"fa_version": 4, "dropout_p": 0.0, "softcap": 0.0, "window_size": None, "block_table": None, "seqused_k": None,
                "q_v": None, "out": None, "output_scale": None, "s_aux": None, "block_sparse_tensors": None,
                "dynamic_causal": None, "aux_tensor_leading_dims": [2], "cp_world_size": 1}
        bad = {n: (a.get(n), want) for n, want in pins.items() if a.get(n) != want}
        if bad or scale is None or not math.isclose(scale, MASKED_MHA_FA4_GLM53["SCALE"], rel_tol=1e-12):
            return unsupported(node, "masked MHA arguments differ from GLM-5.3's masked prefill", mismatches=bad, softmax_scale=scale)
        if not isinstance(aux, list) or len(aux) != 1 or not isinstance(aux[0], ViewDesc) or a.get("mask_mod") is None:
            return unsupported(node, "masked MHA takes no top-k mask as its one aux tensor", aux=repr(aux)[:200])
        M, causal, lse = q.shape[0], a.get("causal"), a.get("return_softmax_lse")
        if q.shape != (M, NH, DN + DR) or v.shape[1:] != (NH, DV) or k.shape[1:] != (NH, DN + DR) or q.dtype != "bfloat16" \
                or k.dtype != "bfloat16" or v.dtype != "bfloat16" or k.shape[0] != v.shape[0]:
            return unsupported(node, "masked MHA views differ from bf16 q [M,8,256], k [N,8,256] and v [N,8,256]", q=repr(q), k=repr(k),
                               v=repr(v))
        cat = st.get("q")
        if cat is None or (q.alloc, q.strides) != (cat.alloc, cat.strides) or q.offset != cat.offset + (st["rows"] - M) * cat.strides[0]:
            return unsupported(node, "masked MHA does not read the step's last rows of the concatenated q", q=repr(q), staged=repr(cat),
                               step_rows=st["rows"])
        ms = st.setdefault("masked", {})
        if "reqs" not in st:
            reqs = _prefill(node, ctx, M)
            if isinstance(reqs, Unsupported):
                return reqs
            first = len(ctx.start.rows) - M
            starts = [int(ctx.start.rows[first + r0][1]) for _req, r0, _n in reqs]
            if any(starts) and not all(starts):
                return unsupported(node, "a masked prefill step whose requests are not all with or all without context", context=starts)
            st.update(reqs=reqs, M=M, mha_q=q)
            ms.update(first=first, C=starts)
        elif st["M"] != M:
            return unsupported(node, "the masked prefill's calls differ in their rows", rows=M, staged=st["M"])
        if causal is True and k.shape[0] != M:
            return unsupported(node, "the masked prefill's new rows' call does not take a key a row", k=repr(k), rows=M)
        if causal is True and not lse:
            if any(ms["C"]) or outs[0].shape != (M, NH, DV):
                return unsupported(node, "masked MHA without lse in a step with context, or its output is not [M,8,256]",
                                   context=ms["C"], out=repr(outs[0]))
            out = outs[0]
            statics = {**MASKED_MHA_FA4_GLM53, "SCALE": scale}
            parts: list[Compute] = []
            for req, r0, n in st["reqs"]:
                table, kb, vb = RowTable(range(n)), _row_block(k, r0), _row_block(v, r0)
                for j in range(n):
                    mask = self._mask(ctx, ms["first"] + r0 + j, j + 1)
                    if isinstance(mask, str):
                        return unsupported(node, mask, request=req, T=j + 1)
                    parts.append(Compute(bind(MaskedMhaFa4, T=j + 1, LSE=False, **statics), 1,
                                         (Shared(_row(q, r0 + j, (NH, DN + DR))), _keys(kb, j + 1, table), _keys(vb, j + 1, table), mask),
                                         (Shared(_row(out, r0 + j, (NH, DV))),), (node.id,) if not parts else (),
                                         hint=f"{_module(node)}/masked_mha[T={j + 1}]", kernels=(KERNEL,),
                                         attribution=((req, j),), pattern=self.name))
            st["done"] = True
            return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)
        if lse is not True or len(outs) != 2 or not all(ms["C"]):
            return unsupported(node, "masked MHA with context returns no lse, or its step has no context", causal=causal,
                               return_softmax_lse=lse, context=ms["C"])
        if causal is True:
            ms["new"] = {"k": k, "v": v, "out": outs[0], "lse": outs[1]}
            return Transparent("noop", tuple(sorted(node.ids())), hint=f"{_module(node)}/masked_mha staged for the merge", pattern=self.name)
        if "ctx" in ms or k.shape[0] != sum(ms["C"]):
            return unsupported(node, "a masked prefill's context read in more than one chunk", keys=k.shape[0], context=ms["C"])
        # vLLM frees the context's k and v before the merge reads them: they are read here, into fold-private storage
        ck, cv = (_private(x, node.id, i) for i, x in enumerate((k, v)))
        ms["ctx"] = {"k": ck, "v": cv, "out": outs[0], "lse": outs[1]}
        return Group(tuple(Transparent("move", (node.id,) if i == 0 else (), src=Shared(x), dst=Shared(p), hint=f"{_module(node)}/context_{n}",
                                       pattern=self.name) for i, (n, x, p) in enumerate((("k", k, ck), ("v", v, cv)))),
                     tuple(sorted(node.ids())), hint=f"{_module(node)}/masked_mha_context staged for the merge", pattern=self.name)

    def _mask(self, ctx: StepContext, row: int, keys: int) -> Pieces | str:
        """The mask of step row ``row`` over its ``keys`` keys (the module's docstring), else why the step states none."""
        if keys <= TOPK:
            return Pieces(((Const(1, 1, "mask", shared=True, count=keys),),))
        kept = _state(ctx).get("long_masks", {}).get(row)
        if kept is None or kept[0] != long_row_keys(keys, TOPK):
            return "a masked prefill row past TOPK keys has no canonical selection of its keys this step (`DsaTopK`'s mask)"
        bits = kept[1]
        return Pieces(((ViewDesc(bits.alloc, bits.offset, (1, keys), (bits.strides[0], 1), bits.dtype, bits.device),),))

    def _merge(self, node: TreeNode, ctx: StepContext, st: dict) -> Resolution:
        """`MaskedMhaContextFa4_v1{C, T}` per row of the chunk: its heads over the context and over its first T new rows, merged,
        into the merge's output."""
        a, ms = bound_args(node), st["masked"]
        out, po, pl, so, sl = (a.get(n, a.get(f"arg{i}")) for i, n in ((0, "output"), (2, "prefix_output"), (3, "prefix_lse"),
                                                                     (4, "suffix_output"), (5, "suffix_lse")))
        new, ctx_ = ms.get("new"), ms.get("ctx")
        if not (new and ctx_ and st.get("C") == ms["C"] and all(isinstance(x, ViewDesc) for x in (out, po, pl, so, sl))):
            return unsupported(node, "merge_attn_states without both staged masked calls and the context rows")
        if a.get("output_lse", a.get("arg1")) is not None \
                or (po.alloc, so.alloc, pl.alloc, sl.alloc) != (ctx_["out"].alloc, new["out"].alloc, ctx_["lse"].alloc, new["lse"].alloc):
            return unsupported(node, "merge_attn_states does not read the staged partials and their lse", prefix=repr(po), suffix=repr(so))
        M, Cs, q = st["M"], ms["C"], st["mha_q"]
        if out.shape != (M, NH, DV) or out.dtype != "bfloat16":
            return unsupported(node, "merge output differs from the chunk's rows", out=repr(out))
        statics = {n_: MASKED_MHA_FA4_GLM53[n_] for n_ in ("NH", "DN", "DR", "DV", "BN", "DOT", "SCALE")}
        parts: list[Compute] = []
        c0 = 0
        for (req, r0, n), C in zip(st["reqs"], Cs):
            table, ctable = RowTable(range(n)), RowTable(range(C))
            ck, cv, kb, vb = (_row_block(x, at) for x, at in ((ctx_["k"], c0), (ctx_["v"], c0), (new["k"], r0), (new["v"], r0)))
            for j in range(n):
                mask = self._mask(ctx, ms["first"] + r0 + j, C + j + 1)
                if isinstance(mask, str):
                    return unsupported(node, mask, request=req, C=C, T=j + 1)
                parts.append(Compute(bind(MaskedMhaContextFa4, C=C, T=j + 1, **statics), 1,
                                     (Shared(_row(q, r0 + j, (NH, DN + DR))), _keys(ck, C, ctable), _keys(cv, C, ctable),
                                      _keys(kb, j + 1, table), _keys(vb, j + 1, table), mask),
                                     (Shared(_row(out, r0 + j, (NH, DV))),), (node.id,) if not parts else (),
                                     hint=f"{_module(node)}/masked_mha_context[C={C},T={j + 1}]",
                                     kernels=(KERNEL, "merge_attn_states_kernel"), attribution=((req, C + j),), pattern=self.name))
            c0 += C
        st["done"] = True
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=_module(node), pattern=self.name)


__all__ = ["MASKED_OP", "TOPK_MASK_OP", "DsaMaskedPrefill"]
