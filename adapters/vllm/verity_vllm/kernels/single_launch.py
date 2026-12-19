"""Data: the kernels that are one launch making one call, each a `SingleLaunch` with the pins its launch must carry, and the
rules that pick a launch's Definition or statics from its invocation. A dispatcher op's arguments are named as its schema
names them, a Triton or Python launch's as its parameters; a launch's symbol is spelled as the observer reports it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from op_circuits.registry import (act, b1, b1_tp2, bf16_gemm_check, cublas_bf16, cuda_rmsnorm, deepgemm, dsa_norm, mtp_draft,
                                  token_select_nan_first)
from verity.circuits.defs import FunctionDefinition

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from ..model.weights import ScaleLayout, ceil_div
from .kernel import (
    Argument,
    Call,
    Launch,
    Selector,
    Columns,
    Entry,
    Chain,
    Kernel,
    Operand,
    CallRows,
    Paged,
    Parameter,
    Rows,
    Invocation,
    Signature,
    SingleLaunch,
    Statics,
    ViewRule,
    Window,
    Wired,
    computed_rows,
)

TOKEN, SHARED, WHOLE = Rows.PER_TOKEN, Rows.SHARED, Rows.WHOLE
ROW, FLAT = ViewRule.ROW_MAJOR, ViewRule.CONTIGUOUS
D, T, P = Entry.DISPATCHER, Entry.TRITON, Entry.PYTHON

EH_NORM = "vllm.models.deepseek_v32.common.kernels._fused_eh_norm_kernel"
EMBED_NORMS = "vllm.model_executor.layers.fused_embed_norm."
RMS_NORM_INVARIANT = "vllm.model_executor.determinism.batch_invariant._rms_norm_kernel"


def operand(argument: str, name: str, rows: Rows = TOKEN, view: ViewRule | Paged = ROW, columns: Columns | None = None) -> Argument:
    """Argument ``argument`` holding the operation's operand ``name``, or its ``columns``."""
    return Argument(argument=argument, rows=rows, view=view, holds=Operand(name=name, columns=columns))


def parameter(argument: str, name: str, view: ViewRule = FLAT) -> Argument:
    """Argument ``argument`` holding parameter ``name`` of the operation's module."""
    return Argument(argument=argument, rows=SHARED, view=view, holds=Parameter(name=name))


def transposed(argument: str, k: int, n: int) -> Argument:
    """The [N, K] weight of a GEMM handed its [K, N] transposed view."""
    return Argument(argument=argument, rows=(Window(start=(0, 0), size=(k, n), order=(1, 0), repeat=1),), view=FLAT,
               holds=Parameter(name="weight"))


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


# ---- norms -------------------------------------------------------------------------------------------------------------

RMSNORM_CUDA = single_launch(
    Signature("_C.rms_norm.default", D, writes=("result",)), cuda_rmsnorm.RMSNormCudaVector8,
    lambda s, m, c: {"N": s.features[0], "EPS": m.eps,
                     "BLOCK": cuda_rmsnorm.launch_block(s.launch_tokens, s.features[0], fused=False)},
    {"x": operand("input", "x"), "w": parameter("weight", "weight")}, {"out": operand("result", "y")}, constants=epsilon)

ADD_RMSNORM_CUDA = single_launch(
    Signature("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), cuda_rmsnorm.RMSNormFusedCudaVector8,
    lambda s, m, c: {"N": m.hidden, "EPS": m.eps, "BLOCK": cuda_rmsnorm.launch_block(s.launch_tokens, m.hidden, fused=True)},
    {"x": operand("input", "x"), "res": operand("residual", "residual"), "w": parameter("weight", "weight")},
    {"out": operand("input", "y"), "res": operand("residual", "residual")}, constants=epsilon)

RMSNORM_TRITON = single_launch(
    Signature(RMS_NORM_INVARIANT, T, writes=("output_ptr",), constants={"BLOCK_SIZE": 1024, "HAS_WEIGHT": True}, warps=4),
    b1.RMSNormTriton, lambda s, m, c: {"N": s.features[0], "EPS": m.eps},
    {"x": operand("input_ptr", "x"), "w": parameter("weight_ptr", "weight")}, {"out": operand("output_ptr", "y")})

ADD_RMSNORM_INVARIANT = single_launch(
    Signature("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), b1.RMSNormFusedCuda,
    lambda s, m, c: {"N": m.hidden, "EPS": m.eps},
    {"x": operand("input", "x"), "res": operand("residual", "residual"), "w": parameter("weight", "weight")},
    {"out": operand("input", "y"), "res": operand("residual", "residual")}, constants=epsilon)

# ---- embedding, activation, add ----------------------------------------------------------------------------------------

EMBEDDING_WHOLE = single_launch(
    Signature("aten.embedding.default", D, writes=()), b1.Embedding, lambda s, m, c: {"V": m.vocab, "H": m.hidden},
    {"tok": operand("indices", "tokens"), "table": parameter("weight", "weight")}, {"out": operand("return", "y")})

EMBEDDING_SHARD = single_launch(
    Signature("_C.vocab_parallel_embedding.default", D, writes=("out",)), b1_tp2.EmbeddingShard,
    lambda s, m, c: {"VS": m.vocab_rows, "H": m.hidden, "START": m.rank * m.vocab_rows},
    {"tok": operand("input_ids", "tokens"), "table": parameter("weight", "weight")}, {"out": operand("out", "y")})

EMBEDDING = Selector(choose=lambda s, m, c: EMBEDDING_WHOLE if m.world == 1 else EMBEDDING_SHARD)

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
        gather = Call(definition=b1.Embedding, statics={"V": model.vocab, "H": h},
                      inputs={"tok": replace(operand("ids_ptr", "tokens"), carried=self.draft),
                              "table": parameter("table_ptr", "weight")},
                      outputs={"out": operand("out_ptr", "y", view=ViewRule.UNSTORED) if self.draft else
                               operand("out_ptr", "y")}, rows=rows)
        row = Wired(launch=0, calls=(0,), port="out")
        if self.draft:
            norm = Call(definition=mtp_draft.MtpEhNorm, statics={"H": h, "BLOCK": block, "WARPS": 4, "EPS": model.eps},
                        inputs={"pos": replace(operand("pos_ptr", "positions"), part=1), "e": row,
                                "p": replace(operand("prev_ptr", "h"), part=1),
                                "ew": replace(parameter("enorm_w_ptr", "enorm.weight"), part=1),
                                "hw": replace(parameter("hnorm_w_ptr", "hnorm.weight"), part=1)},
                        outputs={"out": replace(operand("out_ptr", "y"), part=1)}, rows=rows)
            signature = Signature(EMBED_NORMS + "_fused_embed_eh_norm_kernel", T, writes=("out_ptr",), warps=4,
                                  constants={"BLOCK": block, "H": h, "eps": eps, "out_stride": 2 * h, "prev_stride": h,
                                             "table_stride": h}, grid=(invocation.launch_tokens,))
        else:
            warps = min(32, max(4, block // 512))
            norm = Call(definition=dsa_norm.TritonBlockRMSNorm,
                        statics={"N": h, "BLOCK": block, "WARPS": warps, "EPS": model.eps},
                        inputs={"x": row, "w": replace(parameter("chain_w_ptr", "weight"), part=1)},
                        outputs={"out": replace(operand("normed_ptr", "y"), part=1)}, rows=rows)
            signature = Signature(EMBED_NORMS + "_fused_embed_norm_kernel", T, writes=("out_ptr", "normed_ptr"),
                                  warps=warps, constants={"BLOCK": block, "H": h, "HAS_NORM": True, "eps": eps,
                                                          "table_stride_0": h}, grid=(invocation.launch_tokens,))
        return (Launch(signature=signature, calls=(gather, norm)),)


EMBED_NORM, EMBED_EH_NORM = EmbedNorm(draft=False), EmbedNorm(draft=True)

SILU_MUL = single_launch(
    Signature("_C.silu_and_mul.default", D, writes=("result",)), act.SiluMul, lambda s, m, c: {"I": s.features[1]},
    {"gu": operand("input", "x")}, {"out": operand("result", "y")})

ADD = single_launch(
    Signature("aten.add.Tensor", D, writes=()), b1.ResidualAdd, lambda s, m, c: {"N": s.features[1]},
    {"x": operand("self", "a"), "r": operand("other", "b")}, {"out": operand("return", "y")})

DRAFT_NORM = single_launch(
    Signature(EH_NORM, T, writes=("out_ptr",), warps=4), mtp_draft.MtpEhNorm,
    lambda s, m, c: {"H": m.hidden, "BLOCK": 1 << (m.hidden - 1).bit_length(), "WARPS": 4, "EPS": m.eps},
    {"pos": operand("pos_ptr", "positions"), "e": operand("embeds_ptr", "e"), "p": operand("prev_ptr", "h"),
     "ew": parameter("enorm_w_ptr", "enorm.weight"), "hw": parameter("hnorm_w_ptr", "hnorm.weight")}, {"out": operand("out_ptr", "y")},
    CallRows.TOKENS)

# ---- linears -----------------------------------------------------------------------------------------------------------

MXF8_QUANT = single_launch(
    Signature("_C.per_token_group_fp8_quant_packed.default", D, writes=("output_q", "output_s_packed"),
              constants={"eps": "1e-10", "fp8_max": "448.0", "fp8_min": "-448.0", "group_size": 128}),
    deepgemm.Fp8GroupQuantUe8m0Byte, lambda s, m, c: {"K": s.features[0]},
    {"x": operand("input", "x")},
    {"x_q": operand("output_q", "x_q"), "x_s": operand("output_s_packed", "x_s", view=ViewRule.STRIDED)})

UE8M0_ROWS = ScaleLayout(name="ue8m0_rows", bits=8, leaves=lambda rows, cols, block: rows * 4 * ceil_div(ceil_div(cols, block), 4))
"""DeepGEMM's relayout at load: one row of UE8M0 bytes an output row, a block's byte a K block, in whole 32-bit words."""

MXF8_GEMM = single_launch(
    Signature("vllm.fp8_gemm_nt_op.default", D, writes=("output",), constants={"use_deep_gemm_e8m0": True}),
    deepgemm.ScaledMmMxf8Rows,
    lambda s, m, c: {"K": s.features[0], "N": s.features[1]},
    {"xq": operand("q_input", "x_q"), "sx": operand("input_scale", "x_s"), "w": parameter("weight", "weight"),
     "ws": parameter("weight_scale", "weight_scale_inv", view=ViewRule.STRIDED)}, {"out": operand("output", "y")},
    scales=UE8M0_ROWS)

MXF8_LINEAR = Chain(parts=(MXF8_QUANT, MXF8_GEMM), wires=({}, {"xq": (0, "x_q"), "sx": (0, "x_s")}))
"""DeepGEMM's block-FP8 linear: the activation's packed UE8M0 group quantization, then the GEMM over its rows."""

FLASHINFER_FP8_LINEAR_SMALL, FLASHINFER_FP8_LINEAR_LARGE = (single_launch(
    Signature("vllm.dynamic_flashinfer_deepgemm_blockscale_gemm.default", D, writes=(),
        constants={"group_size": 128, "use_deep_gemm_e8m0": True}),
    definition, lambda s, m, c: {"K": s.features[0], "N": s.features[1]},
    {"x": operand("input", "x"), "w": parameter("weight", "weight"), "ws": parameter("weight_scale", "weight_scale_inv")}, {"out": operand("return", "y")})
    for definition in (deepgemm.FlashInferFp8Linear, deepgemm.DeepGemmFp8Linear))

FLASHINFER_FP8_LINEAR_ROWS = 32
"""The rows from which FlashInfer's block-scaled GEMM hands the launch to DeepGEMM."""

FLASHINFER_FP8_LINEAR = Selector(choose=lambda s, m, c: FLASHINFER_FP8_LINEAR_SMALL
                               if s.launch_tokens < FLASHINFER_FP8_LINEAR_ROWS else FLASHINFER_FP8_LINEAR_LARGE)


def cublas_linear(dot: FunctionDefinition) -> Kernel:
    """`F.linear` of bf16 rows, observed as `aten.linear` (its [N, K] weight as it is), on cuBLAS at the card's
    recorded route: split-K, or the serial chain."""
    outputs = {"out": operand("return", "y")}
    inputs = {"x": operand("input", "x"), "w": parameter("weight", "weight")}

    def choose(s: Invocation, m: Model, c: Configuration) -> Kernel:
        k, n = s.features
        kind, statics = cublas_route("linear", s, c, k, n)
        if kind == "splitk":
            return single_launch(Signature("aten.linear.default", D, writes=()), cublas_bf16.CublasSplitKGemmWord,
                          lambda *_: {"K": k, "N": n, "SPLIT_K": statics["SPLIT_K"], "DOT": dot}, inputs, outputs)
        return single_launch(Signature("aten.linear.default", D, writes=()), b1.GemmV2,
                             lambda *_: {"K": k, "N": n, "DOT": dot}, inputs, outputs)
    return Selector(choose=choose)


# ---- the head ----------------------------------------------------------------------------------------------------------

DRAFT_SELECT = single_launch(
    Signature("aten.argmax.default", D, writes=(), constants={"dim": -1}), token_select_nan_first.TokenSelectNanFirst,
    lambda s, m, c: {"V": m.vocab}, {"logits": operand("self", "logits")}, {"token": replace(operand("return", "tokens"), bits=32)},
    CallRows.TOKENS)
"""A draft pass's selection: torch's argmax over each row of bf16 logits, the first NaN where a row holds one; the
int64 it returns holds the token in its low word."""
