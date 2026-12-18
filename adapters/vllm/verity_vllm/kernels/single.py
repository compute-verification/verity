"""Data: the kernels that are one launch making one call, each a `Single` with the pins its launch must carry, and the
rules that pick a launch's Definition or statics from its shape. A dispatcher op's arguments are named as its schema
names them, a Triton or Python launch's as its parameters; a launch's symbol is spelled as the observer reports it."""

from __future__ import annotations

from collections.abc import Mapping

from op_circuits.registry import act, b1, b1_tp2, bf16_gemm_check, cublas_bf16, cuda_rmsnorm, deepgemm, mtp_draft
from verity.circuits.defs import FunctionDefinition

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from ..model.weights import ScaleLayout, cdiv
from .kernel import (
    Arg,
    Chosen,
    Columns,
    Entry,
    Joined,
    Kernel,
    Operand,
    Over,
    Paged,
    Parameter,
    Rows,
    Shape,
    Signature,
    Single,
    Statics,
    ViewRule,
)

TOKEN, SHARED, WHOLE = Rows.PER_TOKEN, Rows.SHARED, Rows.WHOLE
ROW, FLAT = ViewRule.ROW_MAJOR, ViewRule.CONTIGUOUS
D, T, P = Entry.DISPATCHER, Entry.TRITON, Entry.PYTHON

EH_NORM = "vllm.models.deepseek_v32.common.kernels._fused_eh_norm_kernel"
RMS_NORM_INVARIANT = "vllm.model_executor.determinism.batch_invariant._rms_norm_kernel"


def sig(symbol: str, entry: Entry, *, writes: tuple[str, ...], constants: Mapping[str, int | bool | str] | None = None,
        warps: int | None = None, scratch: tuple[str, ...] = ()) -> Signature:
    return Signature(symbol=symbol, entry=entry, constants=constants or {}, warps=warps, grid=(), writes=writes,
                     scratch=scratch, hardware_order=None)


def o(argument: str, name: str, rows: Rows = TOKEN, view: ViewRule | Paged = ROW, columns: Columns | None = None) -> Arg:
    """Argument ``argument`` holding the operation's operand ``name``, or its ``columns``."""
    return Arg(argument=argument, rows=rows, view=view, holds=Operand(name=name, columns=columns))


def cols(offset: int, width: int, stride: int = 0, count: int = 1) -> Columns:
    return Columns(offset=offset, width=width, stride=stride or width, count=count)


def p(argument: str, name: str, view: ViewRule = FLAT) -> Arg:
    """Argument ``argument`` holding parameter ``name`` of the operation's module."""
    return Arg(argument=argument, rows=SHARED, view=view, holds=Parameter(name=name))


def single(signature: Signature, definition: FunctionDefinition, statics: Statics, inputs: Mapping[str, Arg],
           outputs: Mapping[str, Arg], over: Over = Over.LAUNCH, scales: ScaleLayout | None = None) -> Single:
    grid = (lambda s: (s.launch_tokens,)) if signature.entry is T else None
    return Single(signature=signature, definition=definition, statics=statics, inputs=inputs, outputs=outputs, over=over,
                  grid=grid, scales=scales)


def cublas_route(phase: str, shape: Shape, configuration: Configuration, k: int, n: int) -> tuple[str, dict[str, int]]:
    """cuBLAS's route for a bf16 GEMM of the launch's rows on the card, from the library's recorded route table."""
    for device in configuration.card.drivers:
        try:
            route = bf16_gemm_check.default_cublas_route(phase, shape.launch_tokens, k, n, device)
        except KeyError:
            continue
        if route is not None and route[0] in ("splitk", "non_split"):
            return route
        if route is not None:
            raise Refused("no-kernel", f"cuBLAS {phase}: route kind {route[0]!r} is none this package lifts")
    raise Refused("no-kernel", f"cuBLAS {phase} {shape.launch_tokens}x{k}x{n}: no recorded route on {configuration.card.sku}")


# ---- norms -------------------------------------------------------------------------------------------------------------

RMSNORM_CUDA = single(
    sig("_C.rms_norm.default", D, writes=("result",)), cuda_rmsnorm.RMSNormCudaVector8,
    lambda s, m, c: {"N": s.features[0], "EPS": m.eps,
                     "BLOCK": cuda_rmsnorm.launch_block(s.launch_tokens, s.features[0], fused=False)},
    {"x": o("input", "x"), "w": p("weight", "weight")}, {"out": o("result", "y")})

ADD_RMSNORM_CUDA = single(
    sig("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), cuda_rmsnorm.RMSNormFusedCudaVector8,
    lambda s, m, c: {"N": m.hidden, "EPS": m.eps, "BLOCK": cuda_rmsnorm.launch_block(s.launch_tokens, m.hidden, fused=True)},
    {"x": o("input", "x"), "res": o("residual", "residual"), "w": p("weight", "weight")},
    {"out": o("input", "y"), "res": o("residual", "residual")})

RMSNORM_TRITON = single(
    sig(RMS_NORM_INVARIANT, T, writes=("output_ptr",), constants={"BLOCK_SIZE": 1024, "HAS_WEIGHT": True}, warps=4),
    b1.RMSNormTriton, lambda s, m, c: {"N": s.features[0], "EPS": m.eps},
    {"x": o("input_ptr", "x"), "w": p("weight_ptr", "weight")}, {"out": o("output_ptr", "y")})

ADD_RMSNORM_INVARIANT = single(
    sig("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), b1.RMSNormFusedCuda,
    lambda s, m, c: {"N": m.hidden, "EPS": m.eps},
    {"x": o("input", "x"), "res": o("residual", "residual"), "w": p("weight", "weight")},
    {"out": o("input", "y"), "res": o("residual", "residual")})

# ---- embedding, activation, add ----------------------------------------------------------------------------------------

EMBEDDING_WHOLE = single(
    sig("aten.embedding.default", D, writes=()), b1.Embedding, lambda s, m, c: {"V": m.vocab, "H": m.hidden},
    {"tok": o("indices", "tokens"), "table": p("weight", "weight")}, {"out": o("result", "y")})

EMBEDDING_SHARD = single(
    sig("_C.vocab_parallel_embedding.default", D, writes=("out",)), b1_tp2.EmbeddingShard,
    lambda s, m, c: {"VS": m.vocab_rows, "H": m.hidden, "START": m.rank * m.vocab_rows},
    {"tok": o("input_ids", "tokens"), "table": p("weight", "weight")}, {"out": o("out", "y")})

EMBEDDING = Chosen(choose=lambda s, m, c: EMBEDDING_WHOLE if m.world == 1 else EMBEDDING_SHARD)

SILU_MUL = single(
    sig("_C.silu_and_mul.default", D, writes=("result",)), act.SiluMul, lambda s, m, c: {"I": s.features[1]},
    {"gu": o("input", "x")}, {"out": o("result", "y")})

ADD = single(
    sig("aten.add.Tensor", D, writes=()), b1.ResidualAdd, lambda s, m, c: {"N": s.features[1]},
    {"x": o("self", "a"), "r": o("other", "b")}, {"out": o("return", "y")})

DRAFT_NORM = single(
    sig(EH_NORM, T, writes=("out_ptr",), warps=4), mtp_draft.MtpEhNorm,
    lambda s, m, c: {"H": m.hidden, "BLOCK": 1 << (m.hidden - 1).bit_length(), "WARPS": 4, "EPS": m.eps},
    {"pos": o("pos_ptr", "positions"), "e": o("embeds_ptr", "e"), "p": o("prev_ptr", "h"),
     "ew": p("enorm_w_ptr", "enorm.weight"), "hw": p("hnorm_w_ptr", "hnorm.weight")}, {"out": o("out_ptr", "y")},
    Over.TOKENS)

# ---- linears -----------------------------------------------------------------------------------------------------------

MXF8_QUANT = single(
    sig("_C.per_token_group_fp8_quant_packed.default", D, writes=("output_q", "output_s_packed")),
    deepgemm.Fp8GroupQuantUe8m0Byte, lambda s, m, c: {"K": s.features[0]},
    {"x": o("input", "x")}, {"x_q": o("output_q", "x_q"), "x_s": o("output_s_packed", "x_s")})

UE8M0_ROWS = ScaleLayout(name="ue8m0_rows", bits=8, leaves=lambda rows, cols, block: rows * 4 * cdiv(cdiv(cols, block), 4))
"""DeepGEMM's relayout at load: one row of UE8M0 bytes an output row, a block's byte a K block, in whole 32-bit words."""

MXF8_GEMM = single(
    sig("vllm.fp8_gemm_nt_op.default", D, writes=("output",)), deepgemm.ScaledMmMxf8Rows,
    lambda s, m, c: {"K": s.features[0], "N": s.features[1]},
    {"xq": o("q_input", "x_q"), "sx": o("input_scale", "x_s"), "w": p("weight", "weight"),
     "ws": p("weight_scale", "weight_scale_inv")}, {"out": o("output", "y")}, scales=UE8M0_ROWS)

MXF8_LINEAR = Joined(parts=(MXF8_QUANT, MXF8_GEMM), wires=({}, {"xq": (0, "x_q"), "sx": (0, "x_s")}))
"""DeepGEMM's block-FP8 linear: the activation's packed UE8M0 group quantization, then the GEMM over its rows."""

FLASHINFER_FP8_LINEAR_SMALL, FLASHINFER_FP8_LINEAR_LARGE = (single(
    sig("vllm.dynamic_flashinfer_deepgemm_blockscale_gemm.default", D, writes=(),
        constants={"group_size": 128, "use_deep_gemm_e8m0": True}),
    definition, lambda s, m, c: {"K": s.features[0], "N": s.features[1]},
    {"x": o("input", "x"), "w": p("weight", "weight"), "ws": p("weight_scale", "weight_scale_inv")}, {"out": o("return", "y")})
    for definition in (deepgemm.FlashInferFp8Linear, deepgemm.DeepGemmFp8Linear))

FLASHINFER_FP8_LINEAR_ROWS = 32
"""The rows from which FlashInfer's block-scaled GEMM hands the launch to DeepGEMM."""

FLASHINFER_FP8_LINEAR = Chosen(choose=lambda s, m, c: FLASHINFER_FP8_LINEAR_SMALL
                               if s.launch_tokens < FLASHINFER_FP8_LINEAR_ROWS else FLASHINFER_FP8_LINEAR_LARGE)


def cublas_linear(dot: FunctionDefinition) -> Kernel:
    """`F.linear` of bf16 rows, observed as its `aten.mm`, on cuBLAS at the card's recorded route: split-K, or the
    serial chain."""
    inputs = {"x": o("self", "x"), "w": p("mat2", "weight", ViewRule.TRANSPOSED)}
    outputs = {"out": o("result", "y")}

    def choose(s: Shape, m: Model, c: Configuration) -> Kernel:
        k, n = s.features
        kind, statics = cublas_route("linear", s, c, k, n)
        if kind == "splitk":
            return single(sig("aten.mm.default", D, writes=()), cublas_bf16.CublasSplitKGemmWord,
                          lambda *_: {"K": k, "N": n, "SPLIT_K": statics["SPLIT_K"], "DOT": dot}, inputs, outputs)
        return single(sig("aten.mm.default", D, writes=()), b1.GemmV2, lambda *_: {"K": k, "N": n, "DOT": dot},
                      inputs, outputs)
    return Chosen(choose=choose)


# ---- the head ----------------------------------------------------------------------------------------------------------

TOKEN_SELECT = single(
    sig("aten.argmax.default", D, writes=()), b1.TokenSelect, lambda s, m, c: {"V": m.vocab},
    {"logits": o("self", "logits")}, {"token": o("result", "tokens")}, Over.TOKENS)
