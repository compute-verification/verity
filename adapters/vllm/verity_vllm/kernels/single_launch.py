"""Data: the kernels of one launch, most a `SingleLaunch` (one call), the chains of them, and the rules that pick a
launch's Definition or statics from its invocation. A dispatcher op's arguments are named as its schema names them, a
Triton or Python launch's as its parameters; a launch's symbol is spelled as the observer reports it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from op_circuits.registry import bf16_gemm_check
from operations import embedding, pointwise
from operations.activation import gated
from operations.linear import matmul, scaled_matmul
from operations.norm import rmsnorm
from operations.quant import quantize
from operations.sample import argmax
from verity.circuits.defs import FunctionDefinition

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from ..model.weights import F32_BLOCKS, ScaleLayout, ceil_div
from .kernel import (
    Argument,
    Call,
    CallRows,
    Chain,
    Entry,
    Invocation,
    Kernel,
    Launch,
    Parameter,
    Rows,
    Selector,
    Signature,
    SingleLaunch,
    Statics,
    ViewRule,
    Window,
    Wired,
    column_runs,
    computed_rows,
    operand,
    parameter,
)

TOKEN = Rows.PER_TOKEN
D, T, P = Entry.DISPATCHER, Entry.TRITON, Entry.PYTHON

EH_NORM = "vllm.models.deepseek_v32.common.kernels._fused_eh_norm_kernel"
EMBED_NORMS = "vllm.model_executor.layers.fused_embed_norm."
RMS_NORM_INVARIANT = "vllm.model_executor.determinism.batch_invariant._rms_norm_kernel"


def epsilon_operand(rows: Rows = TOKEN) -> Argument:
    """The model's norm epsilon, an f32 port: in no argument, the plan's constant ``eps``."""
    return operand("epsilon", "eps", rows, view=ViewRule.UNSTORED)


def transposed(argument: str, k: int, n: int) -> Argument:
    """The [N, K] weight of a GEMM handed its [K, N] transposed view."""
    return Argument(argument=argument, rows=(Window(start=(0, 0), size=(k, n), order=(1, 0), repeat=1),),
                    view=ViewRule.CONTIGUOUS, holds=Parameter(name="weight"))


def single_launch(signature: Signature, definition: FunctionDefinition, statics: Statics, inputs: Mapping[str, Argument],
           outputs: Mapping[str, Argument], over: CallRows = CallRows.LAUNCH, scales: ScaleLayout | None = None,
           constants: Callable[[Invocation, Model, Configuration], Mapping[str, int | bool | str]] | None = None
           ) -> SingleLaunch:
    grid = (lambda s: (s.launch_tokens,)) if signature.entry is T else None
    return SingleLaunch(signature=signature, definition=definition, statics=statics, inputs=inputs, outputs=outputs, over=over,
                  grid=grid, scales=scales, constants=constants)


def epsilon(s: Invocation, m: Model, c: Configuration) -> dict[str, str]:
    """A `_C` norm's ``epsilon``, the model's, a float as the observer spells it."""
    return {"epsilon": repr(float(m.eps))}


def cublas_route(phase: str, invocation: Invocation, configuration: Configuration, k: int, n: int) -> tuple[str, dict[str, int]]:
    """cuBLAS's route for a bf16 GEMM of the launch's rows on the card, from the library's recorded route table."""
    for device in configuration.card.drivers:
        try:
            route = bf16_gemm_check.default_cublas_route(phase, invocation.launch_tokens, k, n, device)
        except KeyError:
            continue
        if route is not None and route[0] in ("splitk", "non_split"):
            return route
        if route is not None:
            raise Refused("kernel-missing", f"cuBLAS {phase}: route kind {route[0]!r} has no circuit in this package")
    raise Refused("kernel-missing", f"cuBLAS {phase} {invocation.launch_tokens}x{k}x{n}: no recorded route on {configuration.card.sku}")


def cublas_statics(phase: str, invocation: Invocation, configuration: Configuration, k: int, n: int, dot: FunctionDefinition,
                   output: str) -> dict:
    """`Matmul_v1`'s statics for cuBLAS's recorded route of the launch (`cublas_route`): split-K into an f32 workspace, or
    the serial chain."""
    kind, route = cublas_route(phase, invocation, configuration, k, n)
    kernel = {"kernel": "splitk", "SPLIT_K": route["SPLIT_K"], "partial": "f32"} if kind == "splitk" else {"kernel": "nosplit"}
    return matmul.launch_statics(kernel, depth=k, width=n, step=dot, output=output)


SILU_ROUTINE = "cuda_expf"
"""`silu_and_mul`'s silu: CUDA's `expf`."""


def silu_mul(width: int) -> dict:
    """`GatedActivation_v1`'s statics for vLLM's `silu_and_mul` over rows of ``width`` outputs."""
    return {"width": width, "activation": "silu", "routine": SILU_ROUTINE, "gated": True, "quantization": None}


# ---- norms -------------------------------------------------------------------------------------------------------------

RMSNORM_CUDA = single_launch(
    Signature("_C.rms_norm.default", D, writes=("result",)), rmsnorm.RmsNorm,
    lambda s, m, c: rmsnorm.launch("cuda_vector", s.launch_tokens, s.features[0], None),
    {"x": operand("input", "x"), "weight": parameter("weight", "weight"), "eps": epsilon_operand()},
    {"out": operand("result", "y")}, constants=epsilon)

ADD_RMSNORM_CUDA = single_launch(
    Signature("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), rmsnorm.RmsNorm,
    lambda s, m, c: rmsnorm.launch("cuda_vector", s.launch_tokens, m.hidden, "add"),
    {"x": operand("input", "x"), "residual": operand("residual", "residual"), "weight": parameter("weight", "weight"),
     "eps": epsilon_operand()},
    {"out": operand("input", "y"), "res": operand("residual", "residual")}, constants=epsilon)

RMSNORM_TRITON = single_launch(
    Signature(RMS_NORM_INVARIANT, T, writes=("output_ptr",), constants={"BLOCK_SIZE": 1024, "HAS_WEIGHT": True}, warps=4),
    rmsnorm.RmsNorm, lambda s, m, c: rmsnorm.launch("triton_chunked", s.launch_tokens, s.features[0], None),
    {"x": operand("input_ptr", "x"), "weight": parameter("weight_ptr", "weight"), "eps": epsilon_operand()},
    {"out": operand("output_ptr", "y")})

ADD_RMSNORM_INVARIANT = single_launch(
    Signature("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), rmsnorm.RmsNorm,
    lambda s, m, c: rmsnorm.launch("cuda_scalar", s.launch_tokens, m.hidden, "add"),
    {"x": operand("input", "x"), "residual": operand("residual", "residual"), "weight": parameter("weight", "weight"),
     "eps": epsilon_operand()},
    {"out": operand("input", "y"), "res": operand("residual", "residual")}, constants=epsilon)

# ---- embedding, activation, add ----------------------------------------------------------------------------------------

EMBEDDING_WHOLE = single_launch(
    Signature("aten.embedding.default", D, writes=()), embedding.TokenEmbedding,
    lambda s, m, c: embedding.launch(m.vocab, m.hidden, 1, 0),
    {"token": operand("indices", "tokens"), "table": parameter("weight", "weight")}, {"out": operand("return", "y")})

def shard_indices(s: Invocation, m: Model, c: Configuration) -> dict[str, int]:
    """`VocabParallelEmbeddingShardIndices` of the rank, no token added to the vocabulary: its rows of the padded
    vocabulary cut at the vocabulary's end, the padding rows that leaves it, and an empty added range after them."""
    first, last = min(m.rank * m.vocab_rows, m.vocab), min((m.rank + 1) * m.vocab_rows, m.vocab)
    return {"org_vocab_start_index": first, "org_vocab_end_index": last, "num_org_vocab_padding": m.vocab_rows - (last - first),
            "added_vocab_start_index": m.vocab, "added_vocab_end_index": m.vocab}


EMBEDDING_SHARD = single_launch(
    Signature("_C.vocab_parallel_embedding.default", D, writes=("out",)), embedding.TokenEmbedding,
    lambda s, m, c: embedding.launch(m.vocab_rows, m.hidden, m.world, m.rank),
    {"token": operand("input_ids", "tokens"), "table": parameter("weight", "weight")}, {"out": operand("out", "y")},
    constants=shard_indices)

EMBEDDING = Selector(choose=lambda s, m, c: EMBEDDING_WHOLE if m.world == 1 else EMBEDDING_SHARD,
                     among=(EMBEDDING_WHOLE, EMBEDDING_SHARD))

@dataclass(frozen=True, kw_only=True)
class EmbedNorm:
    """The embedding and the norm after it in one Triton launch a row, where the rank holds the whole table (tensor
    parallel size 1): the gathered row stored as the residual stream and normed by `_rms_norm` over a block of the
    hidden size's next power of two (`fused_embed_norm`); with ``draft``, the draft layer's input norm instead
    (`fused_embed_eh_norm`), the gathered row stored nowhere. Both run over the launch's rows, its padding included."""

    draft: bool

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        h = model.hidden
        block = 1 << (h - 1).bit_length()
        eps = repr(float(model.eps))
        rows = computed_rows(invocation, CallRows.LAUNCH)
        gather = Call(definition=embedding.TokenEmbedding, statics=embedding.launch(model.vocab, h, 1, 0),
                      inputs={"token": replace(operand("ids_ptr", "tokens"), carried=self.draft),
                              "table": parameter("table_ptr", "weight")},
                      outputs={"out": operand("out_ptr", "y", view=ViewRule.UNSTORED) if self.draft else
                               operand("out_ptr", "y")}, rows=rows)
        row = Wired(launch=0, calls=(0,), port="out")
        if self.draft:
            norm = Call(definition=embedding.DraftEmbeddingNorm, statics={"width": h, "block": block, "warps": 4},
                        inputs={"position": replace(operand("pos_ptr", "positions"), part=1), "embedding": row,
                                "previous": replace(operand("prev_ptr", "h"), part=1),
                                "embedding_weight": replace(parameter("enorm_w_ptr", "enorm.weight"), part=1),
                                "previous_weight": replace(parameter("hnorm_w_ptr", "hnorm.weight"), part=1),
                                "eps": replace(epsilon_operand(TOKEN), part=1)},
                        outputs={"out": replace(operand("out_ptr", "y"), part=1)}, rows=rows)
            signature = Signature(EMBED_NORMS + "_fused_embed_eh_norm_kernel", T, writes=("out_ptr",), warps=4,
                                  constants={"BLOCK": block, "H": h, "eps": eps, "out_stride": 2 * h, "prev_stride": h,
                                             "table_stride": h}, grid=(invocation.launch_tokens,))
        else:
            warps = min(32, max(4, block // 512))
            norm = Call(definition=rmsnorm.RmsNorm,
                        statics=rmsnorm.launch("triton_block", invocation.launch_tokens, h, None, warps=warps),
                        inputs={"x": row, "weight": replace(parameter("chain_w_ptr", "weight"), part=1),
                                "eps": replace(epsilon_operand(TOKEN), part=1)},
                        outputs={"out": replace(operand("normed_ptr", "y"), part=1)}, rows=rows)
            signature = Signature(EMBED_NORMS + "_fused_embed_norm_kernel", T, writes=("out_ptr", "normed_ptr"),
                                  warps=warps, constants={"BLOCK": block, "H": h, "HAS_NORM": True, "eps": eps,
                                                          "table_stride_0": h}, grid=(invocation.launch_tokens,))
        return (Launch(signature=signature, calls=(gather, norm)),)


EMBED_NORM, EMBED_EH_NORM = EmbedNorm(draft=False), EmbedNorm(draft=True)

def silu_and_mul(width: int) -> SingleLaunch:
    """vLLM's `silu_and_mul` over rows of ``2 * width`` elements, the gate's columns first."""
    def half(i: int) -> Argument:
        cut = column_runs(i * width, width)
        return replace(operand("input", "x", columns=cut), cut=cut)
    return single_launch(Signature("_C.silu_and_mul.default", D, writes=("result",)), gated.GatedActivation,
                         lambda s, m, c: silu_mul(width), {"gate": half(0), "up": half(1)}, {"out": operand("result", "y")})


SILU_MUL = Selector(choose=lambda s, m, c: silu_and_mul(s.features[1]))

ADD = single_launch(
    Signature("aten.add.Tensor", D, writes=()), pointwise.Pointwise,
    lambda s, m, c: {"width": s.features[1], "operation": "add", "format": "bf16", "operand": "vector", "output": "bf16"},
    {"input": operand("self", "a"), "addend": operand("other", "b")}, {"out": operand("return", "y")})

DRAFT_NORM = single_launch(
    Signature(EH_NORM, T, writes=("out_ptr",), warps=4), embedding.DraftEmbeddingNorm,
    lambda s, m, c: {"width": m.hidden, "block": 1 << (m.hidden - 1).bit_length(), "warps": 4},
    {"position": operand("pos_ptr", "positions"), "embedding": operand("embeds_ptr", "e"), "previous": operand("prev_ptr", "h"),
     "embedding_weight": parameter("enorm_w_ptr", "enorm.weight"), "previous_weight": parameter("hnorm_w_ptr", "hnorm.weight"),
     "eps": epsilon_operand()}, {"out": operand("out_ptr", "y")},
    CallRows.TOKENS, constants=lambda s, m, c: {
        "BLOCK": 1 << (m.hidden - 1).bit_length(), "H": m.hidden, "eps": repr(float(m.eps)),
        "embeds_stride": m.hidden, "prev_stride": m.hidden, "out_stride": 2 * m.hidden})

# ---- linears -----------------------------------------------------------------------------------------------------------

MXF8_QUANT = single_launch(
    Signature("_C.per_token_group_fp8_quant_packed.default", D, writes=("output_q", "output_s_packed"),
              constants={"eps": "1e-10", "fp8_max": "448.0", "fp8_min": "-448.0", "group_size": 128}),
    quantize.Quantize, lambda s, m, c: quantize.launch_statics("_C.per_token_group_fp8_quant_packed", s.features[0]),
    {"x": operand("input", "x")},
    {"x_q": operand("output_q", "x_q"), "x_s": operand("output_s_packed", "x_s", view=ViewRule.STRIDED)})

UE8M0_ROWS = ScaleLayout(name="ue8m0_rows", bits=8, leaves=lambda rows, cols, block: rows * 4 * ceil_div(ceil_div(cols, block), 4))
"""DeepGEMM's relayout at load: one row of UE8M0 bytes an output row, a block's byte a K block, in whole 32-bit words."""

MXF8_GEMM = single_launch(
    Signature("vllm.fp8_gemm_nt_op.default", D, writes=("output",), constants={"use_deep_gemm_e8m0": True}),
    scaled_matmul.ScaledMatmul,
    lambda s, m, c: {**scaled_matmul.launch("fp8_gemm_nt", c.card.capability, s.features[0], s.features[1]), "groups": None},
    {"x": operand("q_input", "x_q"), "x_scale": operand("input_scale", "x_s"), "weight": parameter("weight", "weight"),
     "weight_scale": parameter("weight_scale", "weight_scale_inv", view=ViewRule.STRIDED)}, {"out": operand("output", "y")},
    scales=UE8M0_ROWS)

MXF8_LINEAR = Chain(parts=(MXF8_QUANT, MXF8_GEMM), wires=({}, {"x": (0, "x_q"), "x_scale": (0, "x_s")}))
"""DeepGEMM's block-FP8 linear: the activation's packed UE8M0 group quantization, then the GEMM over its rows."""

FLASHINFER_FP8_LINEAR = single_launch(
    Signature("vllm.dynamic_flashinfer_deepgemm_blockscale_gemm.default", D, writes=(),
        constants={"group_size": 128, "use_deep_gemm_e8m0": True}),
    scaled_matmul.ScaledLinear,
    lambda s, m, c: scaled_matmul.launch("dynamic_flashinfer_deepgemm_blockscale_gemm", c.card.capability, s.features[0],
                                         s.features[1], s.launch_tokens),
    {"x": operand("input", "x"), "weight": parameter("weight", "weight"), "weight_scale": parameter("weight_scale", "weight_scale_inv")},
    {"out": operand("return", "y")}, scales=F32_BLOCKS)


def cublas_linear(dot: FunctionDefinition) -> Kernel:
    """`F.linear` of bf16 rows, observed as `aten.linear` (its [N, K] weight as it is), on cuBLAS at the card's
    recorded route: split-K, or the serial chain."""
    return single_launch(Signature("aten.linear.default", D, writes=()), matmul.Matmul,
                         lambda s, m, c: cublas_statics("linear", s, c, *s.features, dot, "bf16"),
                         {"x": operand("input", "x"), "weight": parameter("weight", "weight")},
                         {"out": operand("return", "y")})


# ---- the head ----------------------------------------------------------------------------------------------------------

DRAFT_SELECT = single_launch(
    Signature("aten.argmax.default", D, writes=(), constants={"dim": -1}), argmax.ArgmaxIndex,
    lambda s, m, c: argmax.launch("aten.argmax", m.vocab, "bfloat16"), {"logits": operand("self", "logits")}, {"token": replace(operand("return", "tokens"), bits=32)},
    CallRows.TOKENS)
"""A draft pass's selection: torch's argmax over each row of bf16 logits, the first NaN where a row holds one; the
int64 it returns holds the token in its low word."""
