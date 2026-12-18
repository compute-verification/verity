"""Data: the kernels that are one launch making one call, each a `Single` with the pins its launch must carry, and the
rules that pick a launch's Definition or statics from its shape. A dispatcher op's arguments are named as its schema
names them, a Triton or Python launch's as its parameters."""

from __future__ import annotations

from collections.abc import Mapping

from op_circuits.registry import act, b1, b1_tp2, bf16_gemm_check, cublas_bf16, cuda_rmsnorm, deepgemm, mtp_draft, spec
from verity.circuits.defs import FunctionDefinition

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model
from .kernel import (
    Arg,
    Chosen,
    Held,
    Joined,
    Entry,
    GridRule,
    Kernel,
    Over,
    Rows,
    ScaleLayout,
    Shape,
    Signature,
    Single,
    Statics,
    ViewRule,
    features,
)

TOKEN, SHARED, WHOLE = Rows.PER_TOKEN, Rows.SHARED, Rows.WHOLE
ROW, FLAT = ViewRule.ROW_MAJOR, ViewRule.CONTIGUOUS

def sig(symbol: str, entry: Entry, *, writes: tuple[str, ...], constants: Mapping[str, int | bool | str] | None = None,
        warps: int | None = None, grid: GridRule = GridRule.TOKENS, scratch: tuple[str, ...] = ()) -> Signature:
    return Signature(symbol=symbol, entry=entry, constants=constants or {}, warps=warps, grid=grid, writes=writes,
                     scratch=scratch, hardware_order=None)


def a(argument: str, rows: Rows = TOKEN, view: ViewRule = ROW) -> Arg:
    return Arg(argument=argument, rows=rows, view=view)


def single(signature: Signature, definition: FunctionDefinition, statics: Statics, inputs: Mapping[str, Arg],
           outputs: Mapping[str, Arg], over: Over = Over.LAUNCH) -> Single:
    return Single(signature=signature, definition=definition, statics=statics, inputs=inputs, outputs=outputs, over=over)


D, T, P = Entry.DISPATCHER, Entry.TRITON, Entry.PYTHON

EH_NORM = "vllm.models.deepseek_v32.nvidia.mtp._fused_eh_norm_kernel"
REJECTION_GREEDY = "vllm.v1.sample.rejection_sampler.rejection_greedy_sample_kernel"


# ---- rules -------------------------------------------------------------------------------------------------------------

def cublas_route(phase: str, shape: Shape, configuration: Configuration, k: int, n: int) -> tuple[str, dict[str, int]]:
    """cuBLAS's route for a bf16 GEMM of the launch's rows on the card, from the library's recorded route table."""
    for device in configuration.card.drivers:
        try:
            route = bf16_gemm_check.default_cublas_route(phase, shape.launch_tokens, k, n, device)
        except KeyError:
            continue
        if route is not None:
            return route
    raise Refused("no-kernel", f"cuBLAS {phase} {shape.launch_tokens}x{k}x{n}: no recorded route on {configuration.card.sku}")


# ---- norms -------------------------------------------------------------------------------------------------------------

RMSNORM_CUDA = single(
    sig("_C.rms_norm.default", D, writes=("result",)), cuda_rmsnorm.RMSNormCudaVector8,
    lambda s, m, c: {"N": m.hidden, "EPS": m.eps, "BLOCK": cuda_rmsnorm.launch_block(s.launch_tokens, m.hidden, fused=False)},
    {"x": a("input"), "w": a("weight", SHARED, FLAT)}, {"out": a("result")})

ADD_RMSNORM_CUDA = single(
    sig("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), cuda_rmsnorm.RMSNormFusedCudaVector8,
    lambda s, m, c: {"N": m.hidden, "EPS": m.eps, "BLOCK": cuda_rmsnorm.launch_block(s.launch_tokens, m.hidden, fused=True)},
    {"x": a("input"), "res": a("residual"), "w": a("weight", SHARED, FLAT)}, {"out": a("input"), "res": a("residual")})

RMSNORM_TRITON = single(
    sig("vllm.model_executor.determinism.batch_invariant._rms_norm_kernel", T, writes=("output_ptr",), constants={"BLOCK_SIZE": 1024, "HAS_WEIGHT": True}, warps=4),
    b1.RMSNormTriton, lambda s, m, c: {"N": m.hidden, "EPS": m.eps},
    {"x": a("input_ptr"), "w": a("weight_ptr", SHARED, FLAT)}, {"out": a("output_ptr")})

ADD_RMSNORM_INVARIANT = single(
    sig("_C.fused_add_rms_norm.default", D, writes=("input", "residual")), b1.RMSNormFusedCuda,
    lambda s, m, c: {"N": m.hidden, "EPS": m.eps},
    {"x": a("input"), "res": a("residual"), "w": a("weight", SHARED, FLAT)}, {"out": a("input"), "res": a("residual")})

# ---- embedding, activation, residual -----------------------------------------------------------------------------------

EMBEDDING_WHOLE = single(
    sig("aten.embedding.default", D, writes=()), b1.Embedding, lambda s, m, c: {"V": m.vocab, "H": m.hidden},
    {"tok": a("indices"), "table": a("weight", SHARED, FLAT)}, {"out": a("result")})

EMBEDDING_SHARD = single(
    sig("_C.vocab_parallel_embedding.default", D, writes=("out",)), b1_tp2.EmbeddingShard,
    lambda s, m, c: {"VS": m.vocab_rows, "H": m.hidden, "START": m.rank * m.vocab_rows},
    {"tok": a("input_ids"), "table": a("weight", SHARED, FLAT)}, {"out": a("out")})

EMBEDDING = Chosen(choose=lambda s, m, c: EMBEDDING_WHOLE if m.world == 1 else EMBEDDING_SHARD)

SILU_MUL = single(
    sig("_C.silu_and_mul.default", D, writes=("result",)), act.SiluMul, lambda s, m, c: {"I": features(s, "silu_and_mul")[1]},
    {"gu": a("input")}, {"out": a("result")})

RESIDUAL_ADD = single(
    sig("aten.add.Tensor", D, writes=()), b1.ResidualAdd, lambda s, m, c: {"N": m.hidden},
    {"x": a("self"), "r": a("other")}, {"out": a("result")})

DRAFT_NORM = single(
    sig(EH_NORM, T, writes=("out_ptr",), warps=4), mtp_draft.MtpEhNorm,
    lambda s, m, c: {"H": m.hidden, "BLOCK": 1 << (m.hidden - 1).bit_length(), "WARPS": 4, "EPS": m.eps},
    {"pos": a("pos_ptr"), "e": a("embeds_ptr"), "p": a("prev_ptr"), "ew": a("enorm_w_ptr", SHARED, FLAT),
     "hw": a("hnorm_w_ptr", SHARED, FLAT)}, {"out": a("out_ptr")}, Over.TOKENS)

# ---- linears -----------------------------------------------------------------------------------------------------------

MXF8_QUANT = single(
    sig("_C.per_token_group_fp8_quant_packed.default", D, writes=("output_q", "output_s_packed")), deepgemm.Fp8GroupQuantUe8m0Byte,
    lambda s, m, c: {"K": features(s, "fp8 linear")[0]},
    {"x": a("input")}, {"x_q": a("output_q"), "x_s": a("output_s_packed")})

MXF8_GEMM = single(
    sig("vllm.fp8_gemm_nt_op.default", D, writes=("output",)), deepgemm.ScaledMmMxf8Rows,
    lambda s, m, c: dict(zip(("K", "N"), features(s, "fp8 linear"))),
    {"xq": a("q_input"), "sx": a("input_scale"), "w": a("weight", SHARED, FLAT), "ws": a("weight_scale", SHARED, FLAT)},
    {"out": a("output")})

MXF8_LINEAR = Held(kernel=Joined(parts=(MXF8_QUANT, MXF8_GEMM), wires=({}, {"xq": (0, "x_q"), "sx": (0, "x_s")})),
                   scales=ScaleLayout.UE8M0_ROWS)
"""DeepGEMM's block-FP8 linear: the activation's packed UE8M0 group quantization, then the GEMM over its rows."""

FLASHINFER_FP8_LINEAR_SMALL, FLASHINFER_FP8_LINEAR_LARGE = (single(
    sig("vllm.dynamic_flashinfer_deepgemm_blockscale_gemm.default", D, writes=(), constants={"block": 128, "use_deep_gemm": True}),
    definition, lambda s, m, c: dict(zip(("K", "N"), features(s, "fp8 linear"))),
    {"x": a("input"), "w": a("weight", SHARED, FLAT), "ws": a("weight_scale", SHARED, FLAT)}, {"out": a("result")})
    for definition in (deepgemm.FlashInferFp8Linear, deepgemm.DeepGemmFp8Linear))

FLASHINFER_FP8_LINEAR_ROWS = 32
"""The rows from which FlashInfer's block-scaled GEMM hands the launch to DeepGEMM."""

FLASHINFER_FP8_LINEAR = Chosen(choose=lambda s, m, c: FLASHINFER_FP8_LINEAR_SMALL if s.launch_tokens < FLASHINFER_FP8_LINEAR_ROWS
                               else FLASHINFER_FP8_LINEAR_LARGE)


def cublas_linear(dot: FunctionDefinition) -> Kernel:
    """`F.linear` of bf16 rows, observed as its `aten.mm`, on cuBLAS at the card's recorded route: split-K, or the serial chain."""
    inputs, outputs = {"x": a("self"), "w": a("mat2", SHARED, ViewRule.TRANSPOSED)}, {"out": a("result")}

    def choose(s: Shape, m: Model, c: Configuration) -> Kernel:
        k, n = features(s, "bf16 linear")
        kind, statics = cublas_route("linear", s, c, k, n)
        if kind == "splitk":
            return single(sig("aten.mm.default", D, writes=()), cublas_bf16.CublasSplitKGemmWord,
                          lambda *_: {"K": k, "N": n, "SPLIT_K": statics["SPLIT_K"], "DOT": dot}, inputs, outputs)
        return single(sig("aten.mm.default", D, writes=()), b1.GemmV2, lambda *_: {"K": k, "N": n, "DOT": dot}, inputs, outputs)
    return Chosen(choose=choose)


def batched_gemm(dot: FunctionDefinition, k: Statics) -> Single:
    """`aten.bmm` of each token's heads against a latent absorption; ``k`` gives its B, K and N."""
    return single(sig("aten.bmm.default", D, writes=()), cublas_bf16.BatchedGemmWord, lambda s, m, c: {**k(s, m, c), "DOT": dot},
                  {"x": a("self"), "w": a("mat2", SHARED, FLAT)}, {"out": a("result")}, Over.TOKENS)


# ---- the head ----------------------------------------------------------------------------------------------------------

TOKEN_SELECT = single(
    sig("aten.argmax.default", D, writes=()), b1.TokenSelect, lambda s, m, c: {"V": m.vocab},
    {"logits": a("self")}, {"token": a("result")}, Over.TOKENS)

ACCEPT = single(
    sig(REJECTION_GREEDY, T, writes=("output_token_ids_ptr",), constants={"SYNTHETIC_MODE": False}),
    spec.Accept, lambda s, m, c: {"K": drafts(c)},
    {"cand": a("draft_token_ids_ptr"), "argmax": a("target_argmax_ptr")},
    {"verdict": a("output_token_ids_ptr"), "accepted": a("output_token_ids_ptr"), "appended": a("output_token_ids_ptr")},
    Over.REQUESTS)


def drafts(configuration: Configuration) -> int:
    if configuration.drafting is None:
        raise Refused("no-kernel", "draft verification without drafting")
    return configuration.drafting.tokens

