"""Eager Match patterns of vLLM's BLOCK-SCALED FP8 linear (Hopper): the two custom ops `Fp8LinearMethod.apply` executes for a
pre-quantised checkpoint (`quantization_config`: fp8 / e4m3 / `weight_block_size [G, G]` / dynamic activations) when the kernel
selected is `CutlassFp8BlockScaledMMKernel` (`VLLM_USE_DEEP_GEMM=0`; the DeepGEMM JIT is not the panel's path):

    _C.per_token_group_fp8_quant(x[M,K] bf16, x_q![M,K] e4m3, x_s![M,K/G] f32, G, eps=1e-10, -448, 448, ue8m0=False, col_major, tma)
        -> Compute(Fp8GroupQuant_v1{K,G}, rows=M, (PerRow(x),), (PerRow(x_q), PerRow(x_s)))
    _C.cutlass_scaled_mm(out![M,N] bf16, x_q[M,K] e4m3, W.T [K,N] (view of the e4m3 [N,K] parameter), x_s[M,K/G] f32,
                         Ws.T [K/G,cdiv(N,G)] (view of the f32 [cdiv(N,G),K/G] `weight_scale_inv` parameter), bias=None)
        -> Compute(ScaledMmFp8BlockSharedScale_v1{K,N,G}, rows=M, (PerRow(x_q), PerRow(x_s), Shared(W), Shared(Ws)), (PerRow(out),))

The GEMM's Definition is the record target's `fp8_scale_construction`: `ScaledMmFp8BlockSharedScale_v1` (each weight block's scale
products once), `ScaledMmFp8Block_v1`'s function and signature.

Both registered Definitions (`op_circuits.registry.fp8`) are pinned bit for bit on the H100 against these kernels (the module's
`_QUANT_CONF` / `_BLOCK_CONF` conformance notes).  The GEMM Definition is the blockwise CUTLASS kernel's
arithmetic (k32 steps, `s = FMUL(sfa, sfb)`, FFMA promotion per K-tile in ascending order) over the record target's e4m3 step
(`frontend.targets.scaled_mm_fp8_block_spec`: the v1 forms on hopper, the version 3 forms over `GemmTarget.fp8_block_dot` elsewhere).
A record whose GEMM target has no blockwise step is refused here fail-closed -- another GPU runs another kernel (Marlin /
torch._scaled_mm on Ada, DeepGEMM, its own blockwise CUTLASS kernel), which has no registered Definition; nothing is approximated by a
looser comparison.

Everything the kernels take as a knob that changes VALUES is pinned (`group_size == G`, `eps == 1e-10`, `fp8_min/max == -+448`,
no bias), except `scale_ue8m0`, which selects the quant Definition (`Fp8GroupQuantUe8m0_v1` under power-of-two scales, the
DeepGEMM-default branch); the layout knobs (`column_major_scales`, `tma_aligned`) only change the scale tensor's strides,
which the views carry.  The two weight operands of the GEMM are named per operand (`Compute.roots`) so the comparator can map each
weight range to its own field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from verity.circuits.defs import bind

from op_circuits.registry import deepgemm, fp8
from verity_vllm.replay.events import ViewDesc
from verity_vllm.replay.patterns.geometry import (
    GeometryError,
    as_weight_view,
    is_row_major,
)
from verity_vllm.replay.patterns.ops import as_float, bound_args, first, op_name
from verity_vllm.replay.patterns.resolutions import (
    _fmt,
    attribution_for,
    hint_of,
    unsupported,
)
from verity_vllm.replay.patterns.target import _targets, target_of
from verity_vllm.dispatch import dispatch
from verity_vllm.replay.fold.resolver import (
    Compute,
    Operand,
    PerRow,
    Resolution,
    Shared,
    StepContext,
)
from verity_vllm.replay.fold.tree import TreeNode
from verity_vllm.replay.fold.views import le_bytes

QUANT_EPS = 1e-10
FP8_MAX = 448.0
E4M3 = "float8_e4m3fn"
CUTLASS_KERNEL = "CutlassFp8BlockScaledMMKernel"   # the vLLM kernel class whose arithmetic ScaledMmFp8Block_v1 is


def header_fp8_kernel(ctx: StepContext) -> str | None:
    """The block-scaled FP8 linear kernel class the record's engine carried (`RunHeader.profile["backends"]["fp8_block_gemm_kernel"]`,
    written by `vllm_adapter.profile_manifest` from `fp8_block_gemm_kernel_of(model)`), None when the header does not say."""
    try:
        backends = (ctx.header.profile or {}).get("backends")
        k = backends.get("fp8_block_gemm_kernel") if backends else None
        return k if isinstance(k, str) else None
    except (AttributeError, TypeError):
        return None


def _arg(a: dict[str, Any], *names: str, pos: int) -> Any:
    v = first(*(a.get(n) for n in names))
    return v if v is not None else a.get(f"arg{pos}")


@dataclass
class PerTokenGroupFp8Quant:
    """`_C.per_token_group_fp8_quant` (csrc/quantization/fp8/per_token_group_quant.cu, `per_token_group_quant_8bit_kernel`) on a
    bf16 `[M, K]` activation: per row and per G-wide group, `s = fmaxf-fold(eps, |f32(x)|) / 448` -- under `scale_ue8m0` rounded up
    to a power of two (`SCALE_UE8M0=true`, the DeepGEMM-default branch `moe_kernel_quantize_input` takes on sm_90) -- and
    `q = e4m3(clamp(f32(x) / s))`; both outputs are materialised (`x_q` e4m3 `[M, K]`, `x_s` f32 `[M, K/G]`, column-major when vLLM
    asks for it).  Resolves `Fp8GroupQuant_v1{K,G}`, or `Fp8GroupQuantUe8m0_v1{K,G}` (registry.deepgemm) under `scale_ue8m0`.
    `group` is the G this instance resolves (the checkpoint's weight block for the dense linears, the refined block inside a
    fused-MoE scope), one of `fp8.QUANT_GROUPS`; a launch at another G is refused."""

    group: int
    name: str = "fp8.per_token_group_fp8_quant"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != "per_token_group_fp8_quant":
            return None
        a = bound_args(node)
        x = _arg(a, "input", "x", pos=0)
        xq = _arg(a, "output_q", "output", "out_q", pos=1)
        xs = _arg(a, "output_s", "output_scale", "out_s", pos=2)
        G = _arg(a, "group_size", pos=3)
        eps = as_float(_arg(a, "eps", pos=4))
        lo, hi = as_float(_arg(a, "fp8_min", "min_8bit", pos=5)), as_float(_arg(a, "fp8_max", "max_8bit", pos=6))
        ue8m0 = _arg(a, "scale_ue8m0", "use_ue8m0", pos=7)
        if not (isinstance(x, ViewDesc) and isinstance(xq, ViewDesc) and isinstance(xs, ViewDesc)) or not isinstance(G, int) or eps is None or lo is None or hi is None:
            return unsupported(node, "per_token_group_fp8_quant arguments not bound as expected", args={k: _fmt(v) for k, v in a.items()})
        if self.group != G:
            return unsupported(node, "group size differs from the group this pattern resolves", group_size=G, pinned=self.group)
        if G not in fp8.QUANT_GROUPS:
            return unsupported(node, "group size is not one Fp8GroupQuant_v1 is registered at", group_size=G, registered=list(fp8.QUANT_GROUPS))
        if eps != QUANT_EPS or lo != -FP8_MAX or hi != FP8_MAX:
            return unsupported(node, "quantisation knobs differ from the registered Fp8GroupQuant_v1 (eps 1e-10, [-448, 448])",
                               eps=eps, fp8_min=lo, fp8_max=hi)
        if x.rank != 2 or not is_row_major(x) or xq.shape != x.shape or not is_row_major(xq):
            return unsupported(node, "input / output_q are not row-major [M,K] views of one shape", x=repr(x), xq=repr(xq))
        M, K = x.shape
        if K % G:
            return unsupported(node, "K is not a multiple of the group", K=K, G=G)
        if xs.shape != (M, K // G):
            return unsupported(node, "output_s is not a [M, K/G] view", xs=repr(xs), M=M, K=K, G=G)
        if not (x.dtype == "bfloat16" and xq.dtype == E4M3 and xs.dtype == "float32"):
            return unsupported(node, "Fp8GroupQuant_v1 is bf16 -> (e4m3, f32)", dtypes=[x.dtype, xq.dtype, xs.dtype])
        if bool(ue8m0):
            spec = bind(deepgemm.Fp8GroupQuantUe8m0, K=K, G=G)
        else:
            spec = bind(fp8.Fp8GroupQuant, K=K, G=G)
        return Compute(spec, M, (PerRow(x),), (PerRow(xq), PerRow(xs)), (node.id,),
                       hint=hint_of(node, "fp8_quant"), kernels=("per_token_group_quant_8bit_kernel",),
                       attribution=attribution_for(ctx, M, node.phase), pattern=self.name)


@dataclass
class CutlassScaledMmFp8Block:
    """`_C.cutlass_scaled_mm(out!, a, b, a_scales, b_scales, bias)` with a `[M, K/G]` x `[K/G, cdiv(N, G)]` scale pair = the BLOCKWISE
    dispatch (`cutlass_scaled_mm_blockwise_sm90_fp8` -> `cutlass_3x_gemm_fp8_blockwise<bf16, ...>`).  `b` is `weight.T` (a `[K, N]`
    strides `(1, K)` view of the e4m3 `[N, K]` parameter), `b_scales` is `weight_scale_inv.T` (a `[K/G, cdiv(N, G)]` view of the f32
    `[cdiv(N, G), K/G]` parameter; N may end mid-block, `fp8.weight_blocks`); both must be checkpoint parameters (weight Roots).
    Per-tensor / per-channel scale shapes are a different kernel (`cutlass_scaled_mm_sm90_fp8`, no block promotion) and are refused;
    so is a bias (the epilogue changes)."""

    group: int
    name: str = "fp8.cutlass_scaled_mm_blockwise"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != "cutlass_scaled_mm":
            return None
        a = bound_args(node)
        out = _arg(a, "out", "c", pos=0)
        xq = _arg(a, "a", pos=1)
        b = _arg(a, "b", pos=2)
        xs = _arg(a, "a_scales", pos=3)
        bs = _arg(a, "b_scales", pos=4)
        bias = _arg(a, "bias", pos=5)
        if not (isinstance(out, ViewDesc) and isinstance(xq, ViewDesc) and isinstance(b, ViewDesc) and isinstance(xs, ViewDesc) and isinstance(bs, ViewDesc)):
            return unsupported(node, "cutlass_scaled_mm arguments not bound as expected", args={k: _fmt(v) for k, v in a.items()})
        if bias is not None:
            return unsupported(node, "bias epilogue: ScaledMmFp8Block_v1 has none", bias=repr(bias) if isinstance(bias, ViewDesc) else bias)
        tp, _recorded = target_of(ctx)
        T = _targets()
        try:
            T.fp8_block_dot(tp)
        except T.UnregisteredTarget as e:
            return unsupported(node, str(e), compute_capability=list(tp.compute_capability))
        # the record must ATTEST the kernel class its FP8 linears carried (`RunHeader.profile.backends.fp8_block_gemm_kernel`, read back
        # from `Fp8LinearMethod.fp8_linear` by the capture engine): `_C.cutlass_scaled_mm` is also reachable from other kernel classes'
        # fallbacks, and a header without the read-back (an older capture) does not say which kernel ran -- refused, never assumed
        kernel = header_fp8_kernel(ctx)
        if kernel != CUTLASS_KERNEL:
            return unsupported(node, "the record does not attest CutlassFp8BlockScaledMMKernel for its FP8 linears (RunHeader.profile."
                                     "backends.fp8_block_gemm_kernel); ScaledMmFp8Block_v1 is that kernel's arithmetic", fp8_block_gemm_kernel=kernel)
        G = self.group
        if xq.rank != 2 or not is_row_major(xq) or out.rank != 2 or not is_row_major(out) or out.shape[0] != xq.shape[0]:
            return unsupported(node, "a / out are not row-major [M,K] / [M,N] views", a=repr(xq), out=repr(out))
        M, K = xq.shape
        N = out.shape[1]
        if K % G:
            return unsupported(node, "K is not a multiple of the block", K=K, N=N, G=G)
        if xs.shape != (M, K // G):
            return unsupported(node, "a_scales is not the per-token-group [M, K/G] scale (per-tensor / per-channel scaling is another kernel)",
                               a_scales=repr(xs), M=M, K=K, G=G)
        try:
            w = as_weight_view(b, K, N)
            ws = as_weight_view(bs, K // G, fp8.weight_blocks(N, G))
        except GeometryError as e:
            return unsupported(node, str(e))
        if not (xq.dtype == E4M3 and w.dtype == E4M3 and xs.dtype == "float32" and ws.dtype == "float32" and out.dtype == "bfloat16"):
            return unsupported(node, "ScaledMmFp8Block_v1 is (e4m3, f32 scales) -> bf16", dtypes=[xq.dtype, w.dtype, xs.dtype, ws.dtype, out.dtype])
        wroots, sroots = ctx.roots_of(w), ctx.roots_of(ws)
        if not any(r.role == "weight" for r in wroots) or not any(r.role == "weight" for r in sroots):
            return unsupported(node, "b / b_scales are not checkpoint parameters (weight Roots)", b=repr(w), b_scales=repr(ws))
        wname, sname = wroots[0].name, sroots[0].name
        return Compute(T.scaled_mm_fp8_block_spec(tp, K, N, G), M, (PerRow(xq), PerRow(xs), Shared(w), Shared(ws)), (PerRow(out),),
                       (node.id,), hint=hint_of(node, wname), kernels=dispatch.SYMBOLS["cutlass_block_fp8"],
                       attribution=attribution_for(ctx, M, node.phase), pattern=self.name, roots=(None, None, wname, sname))


@dataclass
class DynamicDeepGemmFp8Linear:
    """`vllm.dynamic_flashinfer_deepgemm_blockscale_gemm(x[M,K] bf16, weight[N,K] e4m3, weight_scale[cdiv(N,128),K/128] f32, 128,
    True)`: vLLM's default Hopper block-FP8 linear (GLM-5.3's attention and dense projections), one custom op whose kernels the
    observer never sees.  Below 32 rows it is FlashInfer's (`deepgemm.FlashInferFp8Linear_v1{K,N}`, y), from 32 DeepGEMM's
    (`deepgemm.DeepGemmFp8Linear_v1{K,N}`, (q, s, y), only y in memory): the Build's `DynamicDeepGemmFp8LinearRule`, row for row.
    The weight and its scale are the op's own parameters (load-time ue8m0 requantised), named per operand."""

    name: str = "fp8.dynamic_deepgemm_linear"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != "dynamic_flashinfer_deepgemm_blockscale_gemm":
            return None
        a = bound_args(node)
        x, w, ws = _arg(a, "input", pos=0), _arg(a, "weight", pos=1), _arg(a, "weight_scale", pos=2)
        group, ue8m0 = _arg(a, "group_size", pos=3), _arg(a, "use_deep_gemm_e8m0", pos=4)
        outs = node.output_views()
        if not (isinstance(x, ViewDesc) and isinstance(w, ViewDesc) and isinstance(ws, ViewDesc)) or len(outs) != 1:
            return unsupported(node, "dynamic FP8 linear arguments not bound as expected", args={k: _fmt(v) for k, v in a.items()})
        out = outs[0]
        if group != 128 or ue8m0 is not True:
            return unsupported(node, "the Build's rule is group_size 128 with use_deep_gemm_e8m0", group_size=group, use_deep_gemm_e8m0=ue8m0)
        if x.rank != 2 or not is_row_major(x) or out.rank != 2 or not is_row_major(out) or w.rank != 2 or not is_row_major(w):
            return unsupported(node, "input / weight / output are not row-major matrices", x=repr(x), w=repr(w), out=repr(out))
        M, K = x.shape
        N = w.shape[0]
        if w.shape != (N, K) or out.shape != (M, N) or K % 128 or ws.shape != (fp8.weight_blocks(N, 128), K // 128) or not is_row_major(ws):
            return unsupported(node, "shapes are not [M,K] x [N,K] -> [M,N] with [cdiv(N,128), K/128] scales", x=repr(x), w=repr(w), ws=repr(ws), out=repr(out))
        if not (x.dtype == "bfloat16" and w.dtype == E4M3 and ws.dtype == "float32" and out.dtype == "bfloat16"):
            return unsupported(node, "the dynamic FP8 linear is (bf16, e4m3, f32 scales) -> bf16", dtypes=[x.dtype, w.dtype, ws.dtype, out.dtype])
        wroots, sroots = ctx.roots_of(w), ctx.roots_of(ws)
        if not any(r.role == "weight" for r in wroots) or not any(r.role == "weight" for r in sroots):
            return unsupported(node, "weight / weight_scale are not checkpoint parameters (weight Roots)", w=repr(w), ws=repr(ws))
        tp, _recorded = target_of(ctx)
        if (kernel := _targets().registered_kernel(tp, "fp8_block_linear")) not in (None, "flashinfer_deepgemm"):
            return unsupported(node, f"fp8_block_linear on cc {tp.capability_str} runs {kernel!r}, whose Definition reads the weight "
                                     "scales as UE8M0 bytes, a field the f32 parameter only derives", K=K, N=N, M=M)
        wname, sname = wroots[0].name, sroots[0].name
        outputs: tuple[Operand | None, ...]
        kernels: tuple[str, ...]
        if M < 32:
            spec, outputs, kernels = bind(deepgemm.FlashInferFp8Linear, K=K, N=N), (PerRow(out),), ("fp8_blockscale", "trtllm", "swapAB")
        else:
            spec, outputs, kernels = bind(deepgemm.DeepGemmFp8Linear, K=K, N=N), (None, None, PerRow(out)), ("per_token_group_quant", "fp8_gemm")
        return Compute(spec, M, (PerRow(x), Shared(w), Shared(ws)), outputs, tuple(sorted(node.ids())), hint=hint_of(node, wname),
                       kernels=kernels, attribution=attribution_for(ctx, M, node.phase), pattern=self.name, roots=(None, wname, sname))


def _packed_scale_rows(v: ViewDesc, rows: int, nk: int) -> ViewDesc | None:
    """The first nk UE8M0 bytes of each of the ``rows`` rows of an int32 [rows, cdiv(nk, 4)] packed scale tensor, as a uint8
    [rows, words, bytes] view of its little-endian bytes; None where its shape or dtype is not that, or nk bytes are not a run of
    whole words (nk % 4 == 0) or of the one word's first bytes."""
    words = deepgemm.packed_bytes(nk) // 4
    if v.dtype != "int32" or v.shape != (rows, words) or (nk % 4 and words != 1):
        return None
    b = le_bytes(v)
    return ViewDesc(b.alloc, b.offset, (rows, words, min(nk, 4)), b.strides, b.dtype, b.device)


def _mxf8_refusal(ctx: StepContext) -> str | None:
    return _targets().recognized(target_of(ctx)[0], "deepgemm_mxf8", "linear", "fp8_block128")


def _mxf8_calls(ctx: StepContext) -> tuple[Any, ...]:
    """The Definitions of the record target's `deepgemm_mxf8` row, in call order (the quantiser, the GEMM); after `_mxf8_refusal`."""
    row = dispatch.recognize(target_of(ctx)[0].sm_arch, "deepgemm_mxf8", "linear", "fp8_block128")
    return tuple(dispatch.resolve(c) for c in row.calls)


@dataclass
class PackedFp8GroupQuant:
    """`_C.per_token_group_fp8_quant_packed(x[M,K] bf16, x_q![M,K] e4m3, x_s![M,cdiv(K/128,4)] int32, 128, 1e-10, -448, 448)`: the
    sm_100 block-FP8 linear's input quantiser (`per_token_group_quant_fp8_packed_for_deepgemm`), each row's K/128 scales as UE8M0 bytes
    four to an int32, the int32 tensor MN-major and TMA-aligned: `deepgemm.Fp8GroupQuantUe8m0Byte_v1{K}`, its scale bytes written
    into the words' bytes.  Bound where the record target's ``fp8_block_linear`` is DeepGEMM's sm_100 kernel."""

    name: str = "fp8.per_token_group_fp8_quant_packed"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != "per_token_group_fp8_quant_packed":
            return None
        a = bound_args(node)
        x, xq, xs = _arg(a, "input", pos=0), _arg(a, "output_q", pos=1), _arg(a, "output_s_packed", pos=2)
        G, eps = _arg(a, "group_size", pos=3), as_float(_arg(a, "eps", pos=4))
        lo, hi = as_float(_arg(a, "fp8_min", pos=5)), as_float(_arg(a, "fp8_max", pos=6))
        if not (isinstance(x, ViewDesc) and isinstance(xq, ViewDesc) and isinstance(xs, ViewDesc)):
            return unsupported(node, "per_token_group_fp8_quant_packed arguments not bound as expected", args={k: _fmt(v) for k, v in a.items()})
        if (why := _mxf8_refusal(ctx)) is not None:
            return unsupported(node, why)
        if G != fp8.FP8_BLOCK or eps != QUANT_EPS or lo != -FP8_MAX or hi != FP8_MAX:
            return unsupported(node, "quantisation knobs differ from Fp8GroupQuantUe8m0Byte_v1 (group 128, eps 1e-10, [-448, 448])",
                               group_size=G, eps=eps, fp8_min=lo, fp8_max=hi)
        if x.rank != 2 or not is_row_major(x) or xq.shape != x.shape or not is_row_major(xq) or x.shape[1] % fp8.FP8_BLOCK:
            return unsupported(node, "input / output_q are not row-major [M,K] views of one shape, K a multiple of 128", x=repr(x), xq=repr(xq))
        if not (x.dtype == "bfloat16" and xq.dtype == E4M3):
            return unsupported(node, "Fp8GroupQuantUe8m0Byte_v1 is bf16 -> e4m3", dtypes=[x.dtype, xq.dtype])
        M, K = x.shape
        s = _packed_scale_rows(xs, M, K // fp8.FP8_BLOCK)
        if s is None:
            return unsupported(node, "output_s_packed is not int32 [M, cdiv(K/128, 4)] holding whole words or one word's first bytes",
                               xs=repr(xs), M=M, K=K)
        return Compute(bind(_mxf8_calls(ctx)[0], K=K), M, (PerRow(x),), (PerRow(xq), PerRow(s)), (node.id,),
                       hint=hint_of(node, "fp8_quant"), kernels=("per_token_group_quant_8bit_packed_kernel",),
                       attribution=attribution_for(ctx, M, node.phase), pattern=self.name)


@dataclass
class DeepGemmMxf8Gemm:
    """`vllm.fp8_gemm_nt_op(q[M,K] e4m3, s[M,cdiv(K/128,4)] int32, w[N,K] e4m3, ws[N,cdiv(K/128,4)] int32, out![M,N] bf16, True)`:
    DeepGEMM's sm_100 `fp8_gemm_nt` over packed UE8M0 scales, the weight's a byte row an output row (`deepgemm.ScaledMmMxf8Rows_v1
    {K,N}`, the weights field in `model.fp8_weight_scales_type`'s ``ue8m0_rows`` layout).  Bound where the record target's
    ``fp8_block_linear`` is DeepGEMM's sm_100 kernel; the weight and its scale are the layer's parameters (weight Roots)."""

    name: str = "fp8.deepgemm_mxf8_gemm"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != "fp8_gemm_nt_op":
            return None
        a = bound_args(node)
        xq, xs, w, ws = _arg(a, "q_input", pos=0), _arg(a, "input_scale", pos=1), _arg(a, "weight", pos=2), _arg(a, "weight_scale", pos=3)
        out, e8m0 = _arg(a, "output", pos=4), _arg(a, "use_deep_gemm_e8m0", pos=5)
        if not all(isinstance(v, ViewDesc) for v in (xq, xs, w, ws, out)):
            return unsupported(node, "fp8_gemm_nt_op arguments not bound as expected", args={k: _fmt(v) for k, v in a.items()})
        if (why := _mxf8_refusal(ctx)) is not None:
            return unsupported(node, why)
        if e8m0 is not True:
            return unsupported(node, "ScaledMmMxf8Rows_v1 reads UE8M0 scales (use_deep_gemm_e8m0)", use_deep_gemm_e8m0=e8m0)
        if xq.rank != 2 or not is_row_major(xq) or w.rank != 2 or not is_row_major(w) or out.rank != 2 or not is_row_major(out):
            return unsupported(node, "q / weight / output are not row-major matrices", q=repr(xq), w=repr(w), out=repr(out))
        (M, K), N = xq.shape, w.shape[0]
        if w.shape != (N, K) or out.shape != (M, N) or K % fp8.FP8_BLOCK:
            return unsupported(node, "shapes are not [M,K] x [N,K] -> [M,N], K a multiple of 128", q=repr(xq), w=repr(w), out=repr(out))
        if not (xq.dtype == w.dtype == E4M3 and out.dtype == "bfloat16"):
            return unsupported(node, "ScaledMmMxf8Rows_v1 is e4m3 x e4m3 -> bf16", dtypes=[xq.dtype, w.dtype, out.dtype])
        nk = K // fp8.FP8_BLOCK
        s = _packed_scale_rows(xs, M, nk)
        words = deepgemm.packed_bytes(nk) // 4
        if s is None or ws.dtype != "int32" or ws.shape != (N, words):
            return unsupported(node, "input / weight scales are not int32 [rows, cdiv(K/128, 4)] packed UE8M0 bytes", xs=repr(xs), ws=repr(ws))
        wroots, sroots = ctx.roots_of(w), ctx.roots_of(ws)
        if not any(r.role == "weight" for r in wroots) or not any(r.role == "weight" for r in sroots):
            return unsupported(node, "weight / weight_scale are not checkpoint parameters (weight Roots)", w=repr(w), ws=repr(ws))
        wname, sname = wroots[0].name, sroots[0].name
        return Compute(bind(_mxf8_calls(ctx)[1], K=K, N=N), M, (PerRow(xq), PerRow(s), Shared(w), Shared(le_bytes(ws))),
                       (PerRow(out),), (node.id,), hint=hint_of(node, wname), kernels=("fp8_gemm_nt",),
                       attribution=attribution_for(ctx, M, node.phase), pattern=self.name, roots=(None, None, wname, sname))
