"""vLLM V1's sampler (d9105ea80 `v1/sample/sampler.py` and, under drafting, `v1/sample/rejection_sampler.py`) on a step whose
requests all sample at a temperature with their own seed, bound to `registry.torch_sampler_words`' and `topp_words`' Definitions.  The
chain, on the float32 widening of each sampled row of the logits (the bonus rows: each request's last; under drafting, the target
rows before them too, the rejection sampler's copy of them):

    logits32.div_(temperature[:, None])                       F32RowDivBy_v1{V}, the request's temperature an input of its run
    _topp_sb_stats / _topp_sb_step x5 / _topp_sb_mask         TopPMask_v2{V,S}, its top_p an input of its run, S the launch's
    probs = logits32.softmax(-1, dtype=float32)               SoftmaxF32RowWords_v1{V}
    q[i].exponential_(generator=g)                            CurandExponentialRowWords_v1{V,SMS,TPS}(seed, offset), then
                                                              CurandOffsetAfterWords_v1{V,SMS,TPS}(offset) into the offset
    probs.div_(q).argmax(-1)                                  F32RowDiv_v1{V}, F32ArgmaxNanFirstWords_v1{V}
    inv_q = q.reciprocal()                                    F32RowReciprocal_v1{V}, the rows of requests with drafts
    uniform_probs[drafts].uniform_(generator=g)               CurandUniformDoubleRowWords_v1{n,SMS,TPS}(seed, offset), then
                                                              CurandOffsetAfterDoubleWords_v1{n,SMS,TPS}(offset) into the offset
    sample_recovered_tokens_kernel                            RecoveredTokenWords_v1{V} a draft: its target row, its request's
                                                              inv_q row and the draft
    rejection_random_sample_kernel                            RejectionRandomSampleWords_v1{K=n,V} a request with n drafts into
                                                              out[b, :n+1]; with none the bonus moved into slot 0

The seed is the request's `seed` parameter and the offset its generator's (`Param("generator")`): what its last seeded call left.
`expand_kernel` (the temperature and top_p per draft), ``temperature == 0`` (`is_greedy`), and a call that samples the rank's
own generator but whose every element read later a seeded call overwrites (`exponential_()` of the recovered tokens' q,
``torch.rand`` of the uniform numbers) claim nothing.  A draft is read where the greedy verify reads it (`spec_verify`): the
step's input row after its logits row; the bonus id is the int64 argmax output its int32 copy was made from.  What has no
Definition is a named gap: top-k, an unseeded request and draft probabilities.

A greedy request (temperature 0) beside them changes the chain where its row is read (`greedy_requests`):

    temperature < eps; where(., 1, temperature)               TemperatureOrOne_v1 a row, its request's temperature an input
    logits32.argmax(-1) (before the temperature)              TokenSelect_v1{V} on every row's bf16 logits
    where(temperature < eps, greedy, random, out=greedy)      TokenWhere_v1 a sampled row: its random sample into the output
    expand_kernel of the temperature (0 -> 1)                 TemperatureOrOne_v1 a draft
    target_logits.argmax(-1) (after top-p)                    F32ArgmaxNanFirstWords_v1{V}, the greedy verify's argmax

A greedy row's numbers (``q``, the uniform numbers, its recovered tokens) are the rank's own generator's, which nothing
whose result is read uses: its quotient and random sample are not computed, and the rejection kernels leave its slots to
the greedy verify (`spec_verify.RejectionGreedy`), so only the sampled rows bind them.  Which rows are greedy is the
run header's fact of each request, as which are prompt chunks is.

A prompt chunk's sample (its request's tokens in the KV cache after the step fewer than it holds) is discarded, and the runner
takes `REWIND` off its generator's offset on the host, where no recorded call shows it: its numbers are still computed (the
quotient's argmax reads every row of q) but nothing moves the offset, which holds only where the call's own advance
(`torch_sampler.curand_launch`, from V and the launch) is that rewind."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

from verity.circuits.defs import bind

from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry import torch_sampler as TS
from verity_vllm.definitions.registry import torch_sampler_words as TW
from verity_vllm.definitions.registry.topp_words import TopPMaskV2
from verity_vllm.observe.events import ViewDesc
from verity_vllm.observe.fold.patterns.geometry import is_int, sub_rows
from verity_vllm.observe.fold.patterns.ops import (
    base_op,
    bound_args,
    first,
    triton_name,
)
from verity_vllm.observe.fold.patterns.resolutions import (
    ComputeGroup,
    _fmt,
    hint_of,
    unsupported,
)
from verity_vllm.observe.fold.patterns.sampling import (
    SCRATCH_VERIFY_ROWS,
    TOPP_FANOUT,
    TOPP_ROUNDS,
    TOPP_STATS_BLOCK,
    TOPP_STEP_BLOCK,
    header_sampling,
    request_sampling,
)
from verity_vllm.observe.fold.patterns.spec_verify import (
    _int_source,
    drafts_per_request,
)
from verity_vllm.observe.fold.patterns.target import record_device, target_of
from verity_vllm.observe.fold.patterns.transparent import widened_source
from verity_vllm.observe.fold.resolver import (
    Compute,
    Const,
    Group,
    Param,
    PerRow,
    Pieces,
    Resolution,
    StepContext,
    Supplied,
    Transparent,
    Unsupported,
    generator_state,
)
from verity_vllm.observe.fold.tree import TreeNode
from verity_vllm.observe.fold.views import row_view

__all__ = ["SeededSampler", "greedy_requests"]

SCRATCH_SEEDED_SAMPLER = "seeded_sampler"   # ctx.scratch key: the chain's tensors by allocation
#: what d9105ea80's runner takes off a discarded sample's generator offset (`gpu_model_runner`'s ``set_offset(get_offset() - 4)``)
REWIND = 4
RECOVERED_KERNEL, RANDOM_KERNEL = "sample_recovered_tokens_kernel", "rejection_random_sample_kernel"
#: sha256 of vLLM d9105ea80's `sample_recovered_tokens_kernel` and `rejection_random_sample_kernel` sources
RECOVERED_SRC_SHA = "03057e4e1a0ff17cf4eefe60974f7237e17103571f7f05a04588cd7a74a7685a"
RANDOM_SRC_SHA = "9f4ce5cdc31ac116a2c7b20e66a3ec42fdf6b10ac619f7ba1afad044ac3ea954"
_TOPP = ("_topp_sb_stats_kernel", "_topp_sb_step_kernel", "_topp_sb_mask_kernel")
#: vLLM's `_SAMPLING_EPS`: a request sampled below it is greedy
SAMPLING_EPS = 1e-5


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _row(v: ViewDesc, i: int) -> ViewDesc:
    return sub_rows(v, i, i + 1)


def greedy_requests(ctx: StepContext) -> frozenset[str]:
    """The step's requests the run header records greedy, sampled beside the others."""
    rs = request_sampling(ctx)
    return frozenset(rid for rid, _, _ in drafts_per_request(ctx) if rid in rs and rs[rid]["temperature"] < SAMPLING_EPS)


@dataclass
class SeededSampler:
    name: str = "sample.seeded"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.phase != "sample" or header_sampling(ctx).get("greedy") is True:
            return None
        if node.is_triton:
            k = triton_name(node)
            if k in _TOPP:
                return self._topp(node, ctx, k)
            if k == "expand_kernel":
                return self._expand(node, ctx)
            if k == RECOVERED_KERNEL:
                return self._recovered(node, ctx)
            if k == RANDOM_KERNEL:
                return self._random(node, ctx)
            return None
        b = base_op(node.op)
        handler = {"aten.clone": self._clone, "aten.div_": self._div, "aten.softmax": self._softmax,
                   "aten.exponential_": self._exponential, "aten.argmax": self._argmax, "aten.reciprocal": self._reciprocal,
                   "aten.eq": self._is_greedy, "aten.rand": self._rand, "aten.uniform_": self._uniform, "aten.lt": self._below_eps,
                   "aten.where": self._where}.get(b)
        return handler(node, ctx) if handler else None

    # -- state ---------------------------------------------------------------------------------------------------------------

    def _state(self, ctx: StepContext) -> dict:
        return ctx.scratch.setdefault(SCRATCH_SEEDED_SAMPLER, {"t": {}, "expanded": {}, "q": {}, "temperature": None, "top_p": None,
                                                           "below_eps": set(), "or_one": None, "recovered": False})

    def _split(self, ctx: StepContext) -> tuple[tuple, tuple]:
        """The step's bonus rows (each request's last logits row) and target rows (its drafts'), as (request, position)."""
        rows = list(ctx.start.logits_rows)
        bonus, target, at = [], [], 0
        for _, _, n in drafts_per_request(ctx):
            target += rows[at:at + n]
            bonus.append(rows[at + n])
            at += n + 1
        return tuple(bonus), tuple(target)

    def _tracked(self, ctx: StepContext, v: Any, fresh: bool = False) -> dict | None:
        """The chain record of an f32 [R, V] view: one this pattern made, or (``fresh``) the widening of the logits rows the
        sampler reads."""
        if not isinstance(v, ViewDesc) or v.dtype != "float32" or v.rank != 2 or v.strides[1] != 1:
            return None
        rec = self._state(ctx)["t"].get(v.alloc)
        if rec is not None:
            return rec if rec["view"].offset == v.offset and rec["view"].shape == v.shape else None
        narrow = widened_source(v, ctx) if fresh else None
        if narrow is None or narrow.shape != v.shape:
            return None
        rows = ctx.scratch.get(SCRATCH_VERIFY_ROWS, {}).get(narrow.alloc)
        if rows is None and len(ctx.start.logits_rows) == ctx.start.num_reqs == v.shape[0]:
            rows = tuple(ctx.start.logits_rows)
        bonus, target = self._split(ctx)
        role = "bonus" if rows == bonus else "target" if rows and rows == target else None
        if role is None:
            return None
        return {"view": v, "rows": tuple(rows), "role": role, "stage": "logits", "S": None, "topp": [], "kernels": []}

    def _put(self, ctx: StepContext, v: ViewDesc, rec: dict, stage: str) -> dict:
        rec = {**rec, "view": v, "stage": stage}
        self._state(ctx)["t"][v.alloc] = rec
        return rec

    def _launch(self, ctx: StepContext) -> tuple[int, int] | str:
        """(SMS, TPS) of torch's distribution kernels on the record's device: its multiprocessors and threads a multiprocessor."""
        from verity.site.device import load_card, number

        from verity_vllm.config import CARD_FILES
        from verity_vllm.engine.profiles.devices import card_sku

        tp, recorded = target_of(ctx)
        try:
            sku = tp.card or card_sku(str(record_device(ctx)))
            warps = int(number(load_card(sku, directory=CARD_FILES)["sm"]["warps"]))
        except (KeyError, TypeError, ValueError) as e:
            return f"no card states the device's threads a multiprocessor: {e}"
        if not recorded and tp.card is None:
            return "the run header records no device"
        return int(tp.num_sms), 32 * warps

    def _value(self, ctx: StepContext, rid: str, name: str, x: float) -> Supplied | Const:
        if getattr(ctx.profile, "registered_values", False):
            return Supplied("run", name, 32, _f32_bits(x), rid)
        return Const(32, _f32_bits(x), name)

    def _requests(self, ctx: StepContext, node: TreeNode, rids, seeded: bool = True) -> dict | Unsupported:
        """The rows' requests' sampling records, each greedy (at a temperature of 0) or sampled at a temperature (with its own
        seed where ``seeded``), top-k off."""
        rs = request_sampling(ctx)
        out = {}
        for rid in rids:
            q = rs.get(rid)
            if q is None:
                return unsupported(node, "sampled row of a request the run header does not record", request=rid)
            if 0.0 < q["temperature"] < SAMPLING_EPS:
                return unsupported(node, "a temperature below vLLM's eps but not 0: the sampler's where and expand_kernel's "
                                         "replace of 0 disagree on it", request=rid)
            if q["top_k"] not in (0, -1):
                return unsupported(node, "a top-k request: the top-k sampler path has no bound Definition", request=rid)
            if seeded and q["seed"] is None and q["temperature"] > 0.0:
                return unsupported(node, "an unseeded request: its numbers come from the rank's own generator, which no input states",
                                   request=rid)
            out[rid] = q
        return out

    # -- the chain -----------------------------------------------------------------------------------------------------------

    def _clone(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        rec = self._tracked(ctx, first(a.get("self"), a.get("arg0")), fresh=True)
        outs = node.output_views()
        if rec is None or rec["role"] != "target" or rec["stage"] != "logits" or not outs or outs[0].shape != rec["view"].shape or outs[0].dtype != "float32":
            return None
        out = outs[0]
        if out.strides != rec["view"].strides:
            return unsupported(node, "a clone of the sampler's logits in another layout", out=repr(out))
        self._put(ctx, out, rec, "logits")
        return Transparent("move", tuple(sorted(node.ids())), src=PerRow(rec["view"]), dst=PerRow(out), rows=out.shape[0],
                           hint=hint_of(node, "the rejection sampler's copy of the target logits"), pattern=self.name)

    def _div(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        x, d = first(a.get("self"), a.get("arg0")), first(a.get("other"), a.get("arg1"))
        rec = self._tracked(ctx, x, fresh=True)
        if rec is None or not isinstance(d, ViewDesc):
            return None
        R, V = x.shape
        st = self._state(ctx)
        if rec["stage"] == "probs" and rec["role"] == "bonus":
            q = st["q"].get(d.alloc)
            if q is None or d.shape != x.shape or d.strides != x.strides or d.dtype != "float32":
                return unsupported(node, "probs.div_ by a tensor that is not the step's seeded exponential numbers", q=_fmt(d))
            sampled = self._sampled_rows(ctx, rec)
            if sorted(q["rows"]) != sampled:
                return unsupported(node, "probs.div_(q) with a sampled row of q no seeded call wrote", written=sorted(q["rows"]), R=R)
            self._put(ctx, x, rec, "quotient")
            if len(sampled) == R:
                return Compute(bind(TW.F32RowDiv, V=V), R, (PerRow(x), PerRow(d)), (PerRow(x),), tuple(sorted(node.ids())),
                               hint=hint_of(node, "probs / q"), kernels=("div_true_kernel_cuda",), attribution=rec["rows"],
                               pattern=self.name)
            return _group([Compute(bind(TW.F32RowDiv, V=V), 1, (PerRow(_row(x, i)), PerRow(_row(d, i))), (PerRow(_row(x, i)),),
                                   tuple(sorted(node.ids())) if j == 0 else (), hint=hint_of(node, f"probs / q row {i}"),
                                   kernels=("div_true_kernel_cuda",) if j == 0 else (), attribution=(rec["rows"][i],), pattern=self.name)
                           for j, i in enumerate(sampled)], self.name)
        if rec["stage"] != "logits":
            return unsupported(node, "a division of the sampler's rows out of the chain's order", stage=rec["stage"])
        if d.dtype != "float32" or d.numel != R or d.rank != 2 or d.shape != (R, 1):
            return unsupported(node, "the temperature divisor is not an f32 [R, 1] view", divisor=repr(d))
        reqs = self._requests(ctx, node, [rid for rid, _ in rec["rows"]], seeded=False)
        if isinstance(reqs, Unsupported):
            return reqs
        greedy = greedy_requests(ctx)
        if rec["role"] == "bonus":
            if greedy and st["or_one"] != d.alloc:
                return unsupported(node, "a step with a greedy request divides by no where(temperature < eps, 1, T)", divisor=repr(d))
            if not greedy:
                if st["temperature"] is not None and st["temperature"].alloc != d.alloc:
                    return unsupported(node, "a second temperature state", divisor=repr(d))
                st["temperature"] = ViewDesc(d.alloc, d.offset, (R,), (d.strides[0],), d.dtype, d.device)
        elif st["expanded"].get(d.alloc) != "temperature":
            return unsupported(node, "the target rows' divisor is not expand_kernel's copy of the temperature", divisor=repr(d))
        self._put(ctx, x, rec, "scaled")
        spec = bind(TW.F32RowDivBy, V=V)
        if greedy:
            parts = [Compute(spec, 1, (PerRow(_row(x, i)), PerRow(_row(d, i))), (PerRow(_row(x, i)),),
                             tuple(sorted(node.ids())) if i == 0 else (), hint=hint_of(node, f"logits / temperature row {i}"),
                             kernels=("div_true_kernel_cuda",) if i == 0 else (), attribution=((rid, pos),), pattern=self.name)
                     for i, (rid, pos) in enumerate(rec["rows"])]
            return _group(parts, self.name)
        parts = [Compute(spec, 1, (PerRow(_row(x, i)), self._value(ctx, rid, "temperature", reqs[rid]["temperature"])),
                         (PerRow(_row(x, i)),), tuple(sorted(node.ids())) if i == 0 else (),
                         hint=hint_of(node, f"logits / temperature row {i}"), kernels=("div_true_kernel_cuda",) if i == 0 else (),
                         attribution=((rid, pos),), pattern=self.name) for i, (rid, pos) in enumerate(rec["rows"])]
        return _group(parts, self.name)

    def _expand(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        src, out = a.get("input_ptr"), a.get("output_ptr")
        st = self._state(ctx)
        kind = next((k for k in ("temperature", "top_p") if isinstance(src, ViewDesc) and st[k] is not None and st[k].alloc == src.alloc), None)
        if kind is None or not isinstance(out, ViewDesc):
            return None
        _, target = self._split(ctx)
        consts = dict(node.triton.constexprs)
        replace = tuple(first(consts.get(k), a.get(k)) for k in ("replace_from", "replace_to"))
        if not all(isinstance(r, (int, float)) for r in replace):
            return unsupported(node, "expand_kernel without its replaced values", replace=_fmt(list(replace)))
        if out.numel != len(target) or out.dtype != "float32":
            return unsupported(node, "expand_kernel's output is not an f32 value a draft", out=repr(out), drafts=len(target))
        if kind == "temperature" and tuple(map(float, replace)) != (0.0, 1.0) or kind == "top_p" and replace[0] != replace[1]:
            return unsupported(node, "expand_kernel replaces a value the bound chain does not", kind=kind, replace=list(replace))
        st["expanded"][out.alloc] = kind
        if kind == "temperature" and greedy_requests(ctx):
            return self._or_one(node, ctx, out, target, "each draft's temperature, 1 where 0", ("expand_kernel",))
        return Transparent("noop", (node.id,), hint=hint_of(node, f"each draft's {kind}: its request's, an input of its run"),
                           kernels=("expand_kernel",), pattern=self.name)

    def _topp(self, node: TreeNode, ctx: StepContext, k: str) -> Resolution | None:
        a = bound_args(node)
        consts = dict(node.triton.constexprs)
        x = first(a.get("LOGITS"), a.get("logits_ptr"))
        rec = self._tracked(ctx, x)
        if rec is None:
            return None
        R, V = x.shape
        if rec["stage"] != "scaled":
            return unsupported(node, f"{k} on rows no temperature divided", stage=rec["stage"])
        if bool(first(consts.get("HAS_K"), a.get("HAS_K"))):
            return unsupported(node, f"{k} with HAS_K: the top-k + top-p split path has no bound Definition")
        kk = first(a.get("K"), a.get("k_ptr"))
        if isinstance(kk, ViewDesc) and kk.alloc != x.alloc:
            return unsupported(node, f"{k} with a top-k buffer bound", k=_fmt(kk))
        vs = first(consts.get("VOCAB_SIZE"), a.get("VOCAB_SIZE"))
        if vs is not None and int(vs) != V:
            return unsupported(node, "VOCAB_SIZE differs from the logits width", VOCAB_SIZE=vs, V=V)
        S = first(consts.get("S"), a.get("S"))
        if not isinstance(S, int) or S <= 0 or S & (S - 1) or S > 32 or rec["S"] not in (None, S):
            return unsupported(node, "S (splits) is not one power of two <= 32 across the split kernels", S=S, chain_S=rec["S"])
        pins = {"_topp_sb_stats_kernel": {"BLOCK": TOPP_STATS_BLOCK},
                "_topp_sb_step_kernel": {"BLOCK": TOPP_STEP_BLOCK, "F": TOPP_FANOUT, "NUM_ROUNDS": TOPP_ROUNDS},
                "_topp_sb_mask_kernel": {"BLOCK": TOPP_STATS_BLOCK, "F": TOPP_FANOUT, "NUM_ROUNDS": TOPP_ROUNDS}}[k]
        for key, want in pins.items():
            got = first(consts.get(key), a.get(key))
            if got != want:
                return unsupported(node, f"{k} {key} differs from the pinned split pipeline", **{key: got, "pinned": want})
        p = first(a.get("P"), a.get("p_ptr"))
        st = self._state(ctx)
        if not isinstance(p, ViewDesc) or p.dtype != "float32" or p.numel != R:
            return unsupported(node, f"{k} P is not an f32 value a row", p=_fmt(p), R=R)
        if rec["role"] == "bonus":
            if st["top_p"] is not None and st["top_p"].alloc != p.alloc:
                return unsupported(node, "a second top_p state", p=repr(p))
            st["top_p"] = p
        elif st["expanded"].get(p.alloc) != "top_p":
            return unsupported(node, "the target rows' P is not expand_kernel's copy of top_p", p=repr(p))
        seen = rec["topp"]
        want = ["_topp_sb_stats_kernel"] + ["_topp_sb_step_kernel"] * TOPP_ROUNDS + ["_topp_sb_mask_kernel"]
        if len(seen) >= len(want) or want[len(seen)] != k:
            return unsupported(node, f"{k} outside stats, {TOPP_ROUNDS} steps, mask", chain=list(seen))
        if k == "_topp_sb_step_kernel":
            ri = first(a.get("ROUND"), consts.get("ROUND"))
            if isinstance(ri, int) and ri != len(seen) - 1:
                return unsupported(node, "_topp_sb_step_kernel round out of order", ROUND=ri, expected=len(seen) - 1)
        rec["S"] = S
        seen.append(k)
        if k != "_topp_sb_mask_kernel":
            return Transparent("noop", (node.id,), hint=hint_of(node, f"top-p split pipeline S={S}: {k} (TopPMask_v2{{V,S}})"),
                               kernels=(k,), pattern=self.name)
        mv = first(consts.get("MASK_VALUE"), a.get("MASK_VALUE"))
        if mv is not None and not (isinstance(mv, float) and math.isinf(mv) and mv < 0):
            return unsupported(node, "_topp_sb_mask_kernel MASK_VALUE is not -inf", MASK_VALUE=mv)
        reqs = self._requests(ctx, node, [rid for rid, _ in rec["rows"]], seeded=False)
        if isinstance(reqs, Unsupported):
            return reqs
        self._put(ctx, x, rec, "masked")
        spec = bind(TopPMaskV2, V=V, S=S)
        parts = [Compute(spec, 1, (PerRow(_row(x, i)), self._value(ctx, rid, "top_p", reqs[rid]["top_p"]), Const(32, S, "splits")),
                         (PerRow(_row(x, i)),), (node.id,) if i == 0 else (), hint=hint_of(node, f"top-p mask row {i}"),
                         kernels=tuple(want) if i == 0 else (), attribution=((rid, pos),), pattern=self.name)
                 for i, (rid, pos) in enumerate(rec["rows"])]
        return _group(parts, self.name)

    def _softmax(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        x = first(a.get("self"), a.get("arg0"))
        rec = self._tracked(ctx, x)
        outs = node.output_views()
        if rec is None or not outs:
            return None
        R, V = x.shape
        dim, out = first(a.get("dim"), a.get("arg1")), outs[0]
        if rec["stage"] != "masked":
            return unsupported(node, "softmax of rows no top-p mask ran on", stage=rec["stage"])
        if dim not in (1, -1) or out.shape != x.shape or out.dtype != "float32" or out.strides != (V, 1) or x.strides != (V, 1):
            return unsupported(node, "softmax not over contiguous f32 rows", x=repr(x), out=repr(out), dim=dim)
        if V < TS.V_MIN or V % 4 or x.offset % 4 or out.offset % 4:
            return unsupported(node, "softmax rows outside cunn_SoftMaxForward<4>'s aligned case (SoftmaxF32Row_v1)", V=V,
                               offsets=[x.offset, out.offset])
        nxt = self._put(ctx, out, rec, "probs")
        if rec["role"] == "target":
            self._state(ctx)["target_probs"] = nxt
        return Compute(bind(TW.SoftmaxF32RowWords, V=V), R, (PerRow(x),), (PerRow(out),), tuple(sorted(node.ids())),
                       hint=hint_of(node, "softmax(-1, float32)"), kernels=("cunn_SoftMaxForward",), attribution=rec["rows"],
                       pattern=self.name)

    def _exponential(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        q = first(a.get("self"), a.get("arg0"))
        if not isinstance(q, ViewDesc) or q.dtype != "float32":
            return None
        st = self._state(ctx)
        recovered = "target_probs" in st
        lam = first(a.get("lambd"), a.get("arg1"))
        if lam not in (None, 1, 1.0):
            return unsupported(node, "exponential_ at a lambda other than 1", lambd=lam)
        rows = drafts_per_request(ctx)
        if a.get("generator") is None:
            if recovered and q.rank == 2 and q.shape[0] == len(rows):
                reqs = self._requests(ctx, node, [rid for rid, _, n in rows if n])
                if isinstance(reqs, Unsupported):
                    return reqs
                st["recovered"] = True
                return Transparent("noop", (node.id,), hint=hint_of(node, "the rank's own exponential numbers for the recovered "
                                                                          "tokens: every row read later a seeded call overwrites"),
                                   pattern=self.name)
            if st["temperature"] is None:
                return None
            bonus, _ = self._split(ctx)
            greedy = greedy_requests(ctx)
            if greedy and q.rank == 2 and q.shape[0] == len(bonus):
                reqs = self._requests(ctx, node, [rid for rid, _ in bonus])
                if isinstance(reqs, Unsupported):
                    return reqs
                return Transparent("noop", (node.id,), hint=hint_of(node, "the rank's own exponential numbers: a greedy row's, "
                                                                          "which no computed result reads, and every other row a "
                                                                          "seeded call overwrites"), pattern=self.name)
            return unsupported(node, "exponential_ from the rank's own generator: an unseeded request's numbers, which no input states")
        if q.rank != 1 or q.strides != (1,) or q.offset % q.shape[0]:
            return unsupported(node, "a seeded exponential_ not on one row of q", q=repr(q))
        V, i = q.shape[0], q.offset // q.shape[0]
        if recovered:
            if i >= len(rows) or not rows[i][2]:
                return unsupported(node, "a seeded exponential_ on a row of no request with drafts", row=i)
            rid, pos = rows[i][0], rows[i][1]
        else:
            bonus, _ = self._split(ctx)
            if i >= len(bonus) or st["temperature"] is None:
                return unsupported(node, "a seeded exponential_ on no sampled row", row=i)
            rid, pos = bonus[i]
        reqs = self._requests(ctx, node, [rid])
        if isinstance(reqs, Unsupported):
            return reqs
        launch = self._launch(ctx)
        if isinstance(launch, str):
            return unsupported(node, f"exponential_'s launch: {launch}")
        SMS, TPS = launch
        known = next((len(r["prompt_token_ids"]) for r in (ctx.header.workload or {}).get("requests") or () if r["request_id"] == rid), None)
        discarded = known is not None and ctx.start.seq_lens.get(rid, known) < known
        if discarded and (recovered or TS.curand_launch(V, SMS, TPS)[1] != REWIND):
            return unsupported(node, "a prompt chunk's sample whose call moves the generator other than vLLM's rewind",
                               request=rid, advance=TS.curand_launch(V, SMS, TPS)[1], rewind=REWIND)
        qs = st["q"].setdefault(q.alloc, {"rows": set(), "recovered": recovered})
        qs["rows"].add(i)
        out = ViewDesc(q.alloc, q.offset, (1, V), (V, 1), q.dtype, q.device)
        state = PerRow(generator_state(ctx.header.workload or {}, rid))
        keys = (rid,)
        numbers = Compute(bind(TW.CurandExponentialRowWords, N=V, SMS=SMS, TPS=TPS), 1, (Param("seed", keys), Param("generator", keys)),
                       (PerRow(out),), tuple(sorted(node.ids())), hint=hint_of(node, f"q[{i}].exponential_(generator)"),
                       kernels=("distribution_nullary_kernel",), attribution=((rid, pos),), pattern=self.name)
        if discarded:
            return numbers
        move = Compute(bind(TW.CurandOffsetAfterWords, N=V, SMS=SMS, TPS=TPS), 1, (Param("generator", keys),), (state,), (),
                       hint=hint_of(node, "the generator's offset after the call"), attribution=((rid, pos),), pattern=self.name)
        return _group([numbers, move], self.name)

    def _sampled_rows(self, ctx: StepContext, rec: dict) -> list[int]:
        greedy = greedy_requests(ctx)
        return [i for i, (rid, _) in enumerate(rec["rows"]) if rid not in greedy]

    def _argmax(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        x = first(a.get("self"), a.get("arg0"))
        greedy = greedy_requests(ctx)
        rec = self._tracked(ctx, x, fresh=bool(greedy))
        outs = node.output_views()
        if rec is None or not outs or rec["stage"] != "quotient" and not greedy:
            return None
        R, V = x.shape
        out = outs[0]
        dim, keep = first(a.get("dim"), a.get("arg1")), first(a.get("keepdim"), a.get("arg2"))
        if dim not in (1, -1) or keep or out.numel != R or not is_int(out):
            return unsupported(node, "argmax of the sampler's rows not along its rows into int [R]", out=repr(out), dim=dim)
        if out.rank == 1:
            out = ViewDesc(out.alloc, out.offset, (R, 1), (out.strides[0], 1), out.dtype, out.device)
        ids = tuple(sorted(node.ids()))
        if rec["stage"] == "logits" and rec["role"] == "bonus":
            narrow = widened_source(x, ctx)
            if narrow is None or narrow.shape != x.shape or narrow.dtype != "bfloat16":
                return unsupported(node, "the greedy argmax's logits are not the exact widening of bf16 logits", x=repr(x))
            self._state(ctx)["greedy_ids"] = out
            return Compute(bind(b1.TokenSelect, V=V), R, (PerRow(narrow),), (PerRow(out),), ids, hint=hint_of(node, "greedy argmax"),
                           kernels=("ArgMaxOps",), attribution=rec["rows"], pattern=self.name)
        if rec["stage"] in ("scaled", "masked") and rec["role"] == "target":
            return Compute(bind(TW.F32ArgmaxNanFirstWords, V=V), R, (PerRow(x),), (PerRow(out),), ids,
                           hint=hint_of(node, "the greedy verify's argmax of the target rows"), kernels=("ArgMaxOps",),
                           attribution=rec["rows"], pattern=self.name)
        if rec["stage"] != "quotient":
            return unsupported(node, "an argmax of the sampler's rows out of the chain's order", stage=rec["stage"], role=rec["role"])
        self._state(ctx)["random_ids"] = out
        spec = bind(TW.F32ArgmaxNanFirstWords, V=V)
        sampled = self._sampled_rows(ctx, rec)
        if len(sampled) == R:
            return Compute(spec, R, (PerRow(x),), (PerRow(out),), ids, hint=hint_of(node, "argmax(probs / q)"), kernels=("ArgMaxOps",),
                           attribution=rec["rows"], pattern=self.name)
        return _group([Compute(spec, 1, (PerRow(_row(x, i)),), (PerRow(_row(out, i)),), ids if j == 0 else (),
                               hint=hint_of(node, f"argmax(probs / q) row {i}"), kernels=("ArgMaxOps",) if j == 0 else (),
                               attribution=(rec["rows"][i],), pattern=self.name) for j, i in enumerate(sampled)], self.name)

    def _reciprocal(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        q = first(a.get("self"), a.get("arg0"))
        st = self._state(ctx)
        qs = st["q"].get(getattr(q, "alloc", None))
        outs = node.output_views()
        if qs is None or not qs["recovered"] or not outs:
            return None
        out = outs[0]
        B, V = q.shape
        if q.strides != (V, 1) or out.shape != q.shape or out.strides != q.strides or out.dtype != "float32":
            return unsupported(node, "reciprocal of q not into contiguous f32 rows", q=repr(q), out=repr(out))
        rows, greedy = drafts_per_request(ctx), greedy_requests(ctx)
        drafted = [i for i, (rid, _, n) in enumerate(rows) if n and rid not in greedy]
        if sorted(qs["rows"]) != drafted:
            return unsupported(node, "reciprocal of q with a drafted request's row no seeded call wrote", written=sorted(qs["rows"]))
        st["inv_q"] = out.alloc
        spec = bind(TW.F32RowReciprocal, V=V)
        parts = [Compute(spec, 1, (PerRow(_row(q, i)),), (PerRow(_row(out, i)),), tuple(sorted(node.ids())) if j == 0 else (),
                         hint=hint_of(node, f"1 / q row {i}"), kernels=("reciprocal_kernel_cuda",) if j == 0 else (),
                         attribution=((rows[i][0], rows[i][1]),), pattern=self.name) for j, i in enumerate(drafted)]
        return _group(parts, self.name)

    def _is_greedy(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        x, s = first(a.get("self"), a.get("arg0")), first(a.get("other"), a.get("arg1"))
        t = self._state(ctx)["temperature"]
        if t is None or not isinstance(x, ViewDesc) or x.alloc != t.alloc or s not in (0, 0.0):
            return None
        what = "the requests the run header records greedy, whose drafts the greedy verify takes" if greedy_requests(ctx) else "no request is"
        return Transparent("noop", tuple(sorted(node.ids())), hint=hint_of(node, f"is_greedy = temperature == 0: {what}"),
                           pattern=self.name)

    def _below_eps(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        x, s = first(a.get("self"), a.get("arg0")), first(a.get("other"), a.get("arg1"))
        outs = node.output_views()
        bonus, _ = self._split(ctx)
        if not greedy_requests(ctx) or not isinstance(x, ViewDesc) or x.dtype != "float32" or x.rank != 1 or x.shape[0] != len(bonus) \
                or not isinstance(s, float) or not math.isclose(s, SAMPLING_EPS) or not outs:
            return None
        st = self._state(ctx)
        if st["temperature"] is not None and st["temperature"].alloc != x.alloc:
            return unsupported(node, "a second temperature state", temperature=repr(x))
        st["temperature"] = x
        st["below_eps"].add(outs[0].alloc)
        return Transparent("noop", tuple(sorted(node.ids())), hint=hint_of(node, "temperature < eps: which requests are greedy, a "
                                                                                 "fact of the run header"), pattern=self.name)

    def _where(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        c, x, y = first(a.get("condition"), a.get("arg0")), first(a.get("self"), a.get("arg1")), first(a.get("other"), a.get("arg2"))
        st = self._state(ctx)
        outs = node.output_views()
        if not isinstance(c, ViewDesc) or c.alloc not in st["below_eps"] or not outs:
            return None
        out = first(a.get("out"), outs[0])
        bonus, _ = self._split(ctx)
        greedy, R = greedy_requests(ctx), len(bonus)
        if isinstance(y, ViewDesc) and y.dtype == "float32" and isinstance(x, (int, float)) and float(x) == 1.0:
            if y.alloc != st["temperature"].alloc or out.dtype != "float32" or out.numel != R or out.rank != 1:
                return unsupported(node, "where(temperature < eps, 1, T) not over the step's temperature into f32 [R]", out=repr(out))
            st["or_one"] = out.alloc
            return self._or_one(node, ctx, out, bonus, "where(temperature < eps, 1, T)")
        ids, rand = st.get("greedy_ids"), st.get("random_ids")
        if not all(isinstance(v, ViewDesc) for v in (x, y, ids, rand)) or x.alloc != ids.alloc or y.alloc != rand.alloc \
                or not is_int(out) or out.numel != R:
            return unsupported(node, "where(temperature < eps, ...) not of the greedy argmax and the random sample into int [R]",
                               self=_fmt(x), other=_fmt(y), out=repr(out))
        reqs = self._requests(ctx, node, [rid for rid, _ in bonus])
        if isinstance(reqs, Unsupported):
            return reqs
        out = ViewDesc(out.alloc, out.offset, (R, 1), (out.strides[0], 1), out.dtype, out.device)
        parts = []
        for i, (rid, pos) in enumerate(bonus):
            g, o = _row(ids, i), _row(out, i)
            if rid in greedy and g == o:
                continue
            src = g if rid in greedy else _row(rand, i)
            parts.append(Compute(bind(TW.TokenWhere), 1, (Const(1, int(rid in greedy), "greedy"), PerRow(g), PerRow(src)), (PerRow(o),),
                                 (), hint=hint_of(node, f"where(greedy, argmax, sample) row {i}"), attribution=((rid, pos),),
                                 pattern=self.name))
        if not parts:
            return Transparent("noop", tuple(sorted(node.ids())), hint=hint_of(node, "where(greedy, argmax, sample): every row greedy, "
                                                                                     "in place"), pattern=self.name)
        return Group(tuple(parts), tuple(sorted(node.ids())), hint=hint_of(node, "where(greedy, argmax, sample)"), pattern=self.name)

    def _or_one(self, node: TreeNode, ctx: StepContext, out: ViewDesc, rows, what: str, kernels: tuple = ()) -> Resolution:
        """Each of ``rows``' temperature, or 1 for a greedy request, into its element of ``out``."""
        reqs = self._requests(ctx, node, list(dict.fromkeys(rid for rid, _ in rows)), seeded=False)
        if isinstance(reqs, Unsupported):
            return reqs
        greedy, stride = greedy_requests(ctx), out.strides[0]
        parts = [Compute(bind(TW.TemperatureOrOne), 1, (Const(1, int(rid in greedy), "greedy"),
                                                         self._value(ctx, rid, "temperature", reqs[rid]["temperature"])),
                         (PerRow(ViewDesc(out.alloc, out.offset + i * stride, (1, 1), (1, 1), out.dtype, out.device)),),
                         tuple(sorted(node.ids())) if i == 0 else (), hint=hint_of(node, f"{what} row {i}"),
                         kernels=kernels if i == 0 else (), attribution=((rid, pos),), pattern=self.name) for i, (rid, pos) in enumerate(rows)]
        return _group(parts, self.name)

    def _rand(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        st = self._state(ctx)
        outs = node.output_views()
        _, target = self._split(ctx)
        if not outs or outs[0].numel != len(target) or outs[0].dtype != "float64":
            return None
        reqs = self._requests(ctx, node, [rid for rid, _, n in drafts_per_request(ctx) if n])
        if isinstance(reqs, Unsupported):
            return reqs
        st["uniform"] = outs[0].alloc
        return Transparent("noop", tuple(sorted(node.ids())), hint=hint_of(node, "the rank's own uniform numbers: every element a "
                                                                                 "seeded uniform_ overwrites"), pattern=self.name)

    def _uniform(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        a = bound_args(node)
        u = first(a.get("self"), a.get("arg0"))
        if not isinstance(u, ViewDesc) or self._state(ctx).get("uniform") != u.alloc:
            return None
        lo, hi = first(a.get("from"), a.get("arg1")), first(a.get("to"), a.get("arg2"))
        if a.get("generator") is None or lo not in (None, 0, 0.0) or hi not in (None, 1, 1.0):
            return unsupported(node, "uniform_ of the drafts' numbers not seeded on [0, 1)", seeded=a.get("generator") is not None,
                               lo=lo, hi=hi)
        starts, at = {}, 0
        for rid, pos, n in drafts_per_request(ctx):
            if n:
                starts[at] = (rid, pos, n)
            at += n
        got = starts.get(u.offset)
        if u.dtype != "float64" or u.rank != 1 or u.strides != (1,) or got is None or got[2] != u.shape[0]:
            return unsupported(node, "a seeded uniform_ not on one request's drafts' numbers", u=repr(u))
        rid, pos, n = got
        reqs = self._requests(ctx, node, [rid])
        if isinstance(reqs, Unsupported):
            return reqs
        launch = self._launch(ctx)
        if isinstance(launch, str):
            return unsupported(node, f"uniform_'s launch: {launch}")
        SMS, TPS = launch
        keys = (rid,)
        out = ViewDesc(u.alloc, u.offset, (1, n), (n, 1), u.dtype, u.device)
        numbers = Compute(bind(TW.CurandUniformDoubleRowWords, N=n, SMS=SMS, TPS=TPS), 1, (Param("seed", keys), Param("generator", keys)),
                          (PerRow(out),), tuple(sorted(node.ids())), hint=hint_of(node, "uniform_probs[drafts].uniform_(generator)"),
                          kernels=("distribution_nullary_kernel",), attribution=((rid, pos),), pattern=self.name)
        move = Compute(bind(TW.CurandOffsetAfterDoubleWords, N=n, SMS=SMS, TPS=TPS), 1, (Param("generator", keys),),
                       (PerRow(generator_state(ctx.header.workload or {}, rid)),), (),
                       hint=hint_of(node, "the generator's offset after the call"), attribution=((rid, pos),), pattern=self.name)
        return _group([numbers, move], self.name)

    def _kernel_args(self, node: TreeNode, ctx: StepContext, sha: str, flags: dict) -> dict | Unsupported:
        """A rejection kernel's arguments, its source vLLM d9105ea80's and its constexprs ``flags``, with no draft probabilities."""
        if node.enter.src_sha != sha or any(node.enter.constexprs.get(k) is not v for k, v in flags.items()):
            return unsupported(node, f"{triton_name(node)}'s source or constexprs differ from vLLM d9105ea80's NO_DRAFT_PROBS path",
                               src_sha=node.enter.src_sha, constexprs={k: node.enter.constexprs.get(k) for k in flags})
        a = bound_args(node)
        if a.get("draft_probs_ptr") is not None:
            return unsupported(node, "rejection with draft probabilities")
        return a

    def _drafts(self, node: TreeNode, ctx: StepContext) -> tuple | Unsupported:
        """(requests with their drafts, each draft's input row view, the target probabilities' view) of the step."""
        st = self._state(ctx)
        reqs = drafts_per_request(ctx)
        sampled = self._requests(ctx, node, [rid for rid, _, _ in reqs])
        if isinstance(sampled, Unsupported):
            return sampled
        iv, row_of = ctx.start.input_ids_view, {rp: i for i, rp in enumerate(ctx.start.rows)}
        missing = [(rid, pos + 1 + p) for rid, pos, n in reqs for p in range(n) if (rid, pos + 1 + p) not in row_of]
        if iv is None or missing:
            return unsupported(node, "a draft is not one of the step's input rows", input_ids_view=repr(iv), missing=missing[:8])
        cand = {(rid, p): row_view(iv, row_of[(rid, pos + 1 + p)]) for rid, pos, n in reqs for p in range(n)}
        return reqs, cand, st["target_probs"]["view"]

    def _recovered(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        st = self._state(ctx)
        if "inv_q" not in st or "target_probs" not in st:
            return None
        a = self._kernel_args(node, ctx, RECOVERED_SRC_SHA, {"NO_DRAFT_PROBS": True, "USE_FP64_GUMBEL": False})
        if isinstance(a, Unsupported):
            return a
        got = self._drafts(node, ctx)
        if isinstance(got, Unsupported):
            return got
        reqs, cand, tp = got
        out, probs, inv_q, V = a.get("output_token_ids_ptr"), a.get("target_probs_ptr"), a.get("inv_q_ptr"), a.get("vocab_size")
        total = sum(n for _, _, n in reqs)
        if not isinstance(out, ViewDesc) or not is_int(out) or out.shape != (total,) or getattr(probs, "alloc", None) != tp.alloc \
                or probs.offset != tp.offset or tp.shape != (total, V) or getattr(inv_q, "alloc", None) != st["inv_q"] \
                or inv_q.shape != (len(reqs), V):
            return unsupported(node, "recovered tokens' arguments differ from the step's drafts", out=repr(out), target_probs=repr(probs),
                               inv_q=repr(inv_q), vocab_size=V, drafts=total)
        spec, parts, j, greedy = bind(TW.RecoveredTokenWords, V=V), [], 0, greedy_requests(ctx)
        for b, (rid, pos, n) in enumerate(reqs):
            for p in range(n):
                if rid in greedy:
                    j += 1
                    continue
                parts.append(Compute(spec, 1, (PerRow(_row(tp, j)), PerRow(_row(inv_q, b)), Pieces(((cand[(rid, p)],),))),
                                     (PerRow(ViewDesc(out.alloc, out.offset + j * out.strides[0], (1, 1), (1, 1), out.dtype, out.device)),),
                                     (), hint=hint_of(node, f"recovered token of draft {p}"), kernels=(RECOVERED_KERNEL,),
                                     attribution=((rid, pos + p),), pattern=self.name))
                j += 1
        st["recovered_ids"] = out.alloc
        if not parts:
            return Transparent("noop", (node.id,), hint=hint_of(node, "sample_recovered_tokens of greedy drafts alone, which nothing reads"),
                               kernels=(RECOVERED_KERNEL,), pattern=self.name)
        return Group(tuple(parts), (node.id,), hint=hint_of(node, "sample_recovered_tokens"), pattern=self.name)

    def _random(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        st = self._state(ctx)
        if "recovered_ids" not in st:
            return None
        a = self._kernel_args(node, ctx, RANDOM_SRC_SHA, {"NO_DRAFT_PROBS": True, "SYNTHETIC_MODE": False})
        if isinstance(a, Unsupported):
            return a
        got = self._drafts(node, ctx)
        if isinstance(got, Unsupported):
            return got
        reqs, cand, tp = got
        out, rec, u, bonus = (a.get(k) for k in ("output_token_ids_ptr", "recovered_token_ids_ptr", "uniform_probs_ptr",
                                                 "bonus_token_ids_ptr"))
        V, K1, total = a.get("vocab_size"), int(a.get("max_spec_len", -1)) + 1, sum(n for _, _, n in reqs)
        if not all(isinstance(v, ViewDesc) for v in (out, rec, u, bonus)) or out.shape != (len(reqs), K1) or out.strides != (K1, 1) \
                or rec.alloc != st["recovered_ids"] or rec.strides != (1,) or u.alloc != st.get("uniform") or u.shape != (total,) or tp.shape != (total, V) \
                or getattr(a.get("target_probs_ptr"), "alloc", None) != tp.alloc or any(n >= K1 for _, _, n in reqs):
            return unsupported(node, "random rejection's arguments differ from the step's drafts", out=repr(out), recovered=repr(rec),
                               uniform=repr(u), bonus=repr(bonus), vocab_size=V, max_spec_len=K1 - 1, drafts=total)
        src = _int_source(bonus, ctx)
        if src.numel != len(reqs):
            return unsupported(node, "the bonus ids are not one a request", bonus=repr(bonus), source=repr(src))
        parts: list[Compute | Transparent] = []
        start, greedy = 0, greedy_requests(ctx)
        for b, (rid, pos, n) in enumerate(reqs):
            if rid in greedy:
                start += n
                continue
            bonus_b = ViewDesc(src.alloc, src.offset + b * src.strides[0], (1,), (1,), src.dtype, src.device)
            slots = ViewDesc(out.alloc, out.offset + b * K1, (1, n + 1), (K1, 1), out.dtype, out.device)
            if n == 0:
                parts.append(Transparent("move", (), src=PerRow(bonus_b), dst=PerRow(slots), rows=1, hint=hint_of(node, "bonus"),
                                         kernels=(RANDOM_KERNEL,), pattern=self.name, token=True))
                continue
            rows = ViewDesc(tp.alloc, tp.offset + start * V, (1, n * V), (n * V, 1), tp.dtype, tp.device)
            us = ViewDesc(u.alloc, u.offset + start, (1, n), (n, 1), u.dtype, u.device)
            recs = ViewDesc(rec.alloc, rec.offset + start * rec.strides[0], (1, n), (n, 1), rec.dtype, rec.device)
            parts.append(Compute(bind(TW.RejectionRandomSampleWords, K=n, V=V), 1,
                                 (PerRow(rows), PerRow(us), Pieces((tuple(cand[(rid, p)] for p in range(n)),)), PerRow(recs),
                                  Pieces(((bonus_b,),))), (PerRow(slots),), (), hint=hint_of(node, "accept"), kernels=(RANDOM_KERNEL,),
                                 attribution=((rid, pos),), pattern=self.name))
            start += n
        if not parts:
            return Transparent("noop", (node.id,), hint=hint_of(node, "rejection_random_sample: every request greedy"),
                               kernels=(RANDOM_KERNEL,), pattern=self.name)
        return Group(tuple(parts), (node.id,), hint=hint_of(node, "rejection_random_sample"), pattern=self.name)


def _group(parts: list, name: str) -> Resolution:
    p = parts[0]
    return ComputeGroup(p.spec, p.rows, p.operands, p.outputs, p.consumed, hint=p.hint, kernels=p.kernels,
                        attribution=p.attribution, pattern=name, also=tuple(parts[1:]))
