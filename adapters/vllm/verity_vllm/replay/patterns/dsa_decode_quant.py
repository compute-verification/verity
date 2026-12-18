"""The decode rows' query of a step that also holds a dense prefill, GLM-5.3 on the FP8 KV cache (`--kv-cache-dtype fp8`, vLLM
d9105ea80): vLLM sends the prefill's rows through ``forward_mha`` (`dsa_dense.DsaDensePrefill`) and then the decode rows alone
through `_DecodeConcatQuantFP8` (model_executor/layers/attention/mla_attention.py:1013), which concatenates each row's absorbed
NoPE heads and its rotated q_pe and quantizes the row under the layer's q_scale.  An engine that compiles nothing enables every
custom op, so the quantisation is the CUDA forward, `_C.static_scaled_fp8_quant`; the index conversion and the decode over these
rows are `dsa.DsaIndexShare`'s and `dsa_trtllm.DsaTrtllmSparseMla`'s (`dsa_cache.mqa_rows`)."""

from __future__ import annotations

from dataclasses import dataclass

from verity.circuits.defs import bind

from op_circuits.registry.fp8_static import Fp8StaticQuantCudaRow
from verity_vllm.replay.events import ViewDesc
from verity_vllm.replay.patterns.dsa_cache import _module, _root, _state, mqa_rows
from verity_vllm.replay.patterns.dsa_flashmla import concat_q_moves
from verity_vllm.dispatch.dsa import SPARSE_MLA_TRTLLM_FP8 as _G
from verity_vllm.replay.patterns.geometry import is_row_major
from verity_vllm.replay.patterns.ops import op_name
from verity_vllm.replay.patterns.resolutions import unsupported
from verity_vllm.replay.fold.resolver import (
    Compute,
    PerRow,
    Resolution,
    Shared,
    StepContext,
)
from verity_vllm.replay.fold.tree import TreeNode

#: the width of a decode row's concatenated query, its heads' latent and rope, which the TRT-LLM-gen fp8 decode reads
QUERY_N = _G["NH"] * (_G["DV"] + _G["DR"])

QUANT_OP = "static_scaled_fp8_quant"


@dataclass
class DsaDecodeConcatQuant:
    """`_DecodeConcatQuantFP8`'s CUDA forward over a step's decode rows: ``cat`` of [D,8,512] and [D,8,64] bf16 into [D,8,576], two
    moves, then ``_C.static_scaled_fp8_quant`` of the concatenation as [D,4608] under one f32 scale, `Fp8StaticQuantCudaRow_v1` a
    row.  A cat of other views is not this pattern's."""

    name = "dsa.decode_concat_quant"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton:
            return None
        name, args, outs = op_name(node.op), node.args, node.output_views()
        staged = _state(ctx).setdefault("decode_concat", {})
        if name == "cat":
            parts = args[0] if args and isinstance(args[0], list) else None
            if not parts or len(parts) != 2 or len(outs) != 1 or not all(isinstance(v, ViewDesc) for v in parts):
                return None
            nope, pe, out = *parts, outs[0]
            D = out.shape[0] if out.rank == 3 else 0
            if (nope.shape, pe.shape, out.shape) != ((D, 8, 512), (D, 8, 64), (D, 8, 576)) or mqa_rows(ctx, D) != D \
                    or not nope.dtype == pe.dtype == out.dtype == "bfloat16" or nope.strides[2] != 1 or pe.strides[2] != 1 \
                    or not is_row_major(out):
                return None
            staged[out.alloc] = out
            return concat_q_moves(node, nope, pe, out, "cat", self.name)
        if name != QUANT_OP or not node.op.startswith("_C."):
            return None
        out, x, scale = (args[i] if i < len(args) else None for i in range(3))
        if not (isinstance(out, ViewDesc) and isinstance(x, ViewDesc) and isinstance(scale, ViewDesc)):
            return unsupported(node, "static fp8 quantisation output, input or scale is not bound")
        cat = staged.pop(x.alloc, None)
        D = x.shape[0] if x.rank == 2 else 0
        if cat is None or (x.offset, x.shape, x.strides) != (cat.offset, (cat.shape[0], QUERY_N), (QUERY_N, 1)) \
                or (out.shape, out.dtype) != (x.shape, "float8_e4m3fn") or not is_row_major(out) \
                or scale.dtype != "float32" or scale.numel != 1:
            return unsupported(node, "static fp8 quantisation is not of the decode rows' concatenated query, bf16 [D,4608] into e4m3 "
                               "under one f32 scale", x=repr(x), out=repr(out), scale=repr(scale), concatenated=repr(cat))
        return Compute(bind(Fp8StaticQuantCudaRow, N=QUERY_N), D, (PerRow(x), Shared(scale)), (PerRow(out),),
                       tuple(sorted(node.ids())), hint=f"{_module(node)}/decode_q", kernels=("scaled_fp8_quant_kernel_strided_group_shape",),
                       attribution=tuple(ctx.start.rows[:D]), pattern=self.name, roots=(None, _root(ctx, scale)))


__all__ = ["QUANT_OP", "DsaDecodeConcatQuant"]
