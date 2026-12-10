"""GLM-5.3's and DeepSeek-V4's served-default BF16 GEMMs, on a target whose `GemmTarget.kernels` registers each launch.

The unbiased linears use cuBLAS's captured per-shape, per-M route.  The MoE gate leaf is emitted only when vLLM dispatches
its cuteDSL ``ll_bf16_gemm`` tier; its larger-token fallback is ``aten.mm.dtype`` and uses cuBLAS's captured f32-output
route, as does a direct ``torch.mm(x, W.T, out_dtype=float32)`` (DeepSeek-V4's compressor GEMMs).  An absent route is
unsupported rather than being interpreted as a non-split launch.  Every route and tier is read at the launch's token count
(`launch_tokens_of`), the request's own rows only for a batch of one.
"""
from __future__ import annotations

import torch
from verity.circuits.refs import Coll
from verity_torch.frontend.rules.base import OpRule, RuleInfo
from verity_torch.frontend.rules.bindings.operands import (
    _strides,
    _untransposed,
)
from verity_torch.frontend.rules.common import (
    from_rows,
    known,
    rows_of,
    shape,
)

from verity_vllm.definitions.registry import bf16_gemm_check
from verity_vllm.program.frontend import targets
from verity_vllm.program.frontend.rules.vllm_bindings.observations import (
    active_device_name,
    active_target_profile,
    launch_tokens_of,
)
from verity_vllm.program.frontend.rules.vllm_iface import iface

aten = torch.ops.aten


def _served_default(launch: str, kernel: str | None) -> str | None:
    """None when the active target runs `kernel` (None: any registered kernel) for `launch` at vLLM's served defaults, else why not."""
    target = active_target_profile()
    if (why := targets.kernel_refusal(target, launch, kernel)) is not None:
        return why
    if target.batch_invariant:
        return "batch invariance selects a different GEMM"
    return None


class CublasLinearRule(OpRule):
    modes = frozenset({"profile"})
    info = RuleInfo(
        "CublasLinear[vllm-default]",
        1,
        "op-binding",
        applies_to="unbiased aten.linear on cc 9.0 without batch invariance",
        preconditions=(
            "bf16 x[...,K] and W[N,K]",
            "the shape and flattened row count have a captured vLLM-default cuBLAS route",
        ),
        evidence_domain="GLM-5.3 BF16 GEMM defaults capture; GO pending its capture-side probe fix",
    )

    def targets(self):
        return {aten.linear.default}

    def applies(self, node, ctx):
        if (why := _served_default("bf16_linear", "cublas")) is not None:
            return why
        x, w = node.args[:2]
        bias = node.args[2] if len(node.args) > 2 else None
        if bias is not None:
            return "the captured default route is for an unbiased linear"
        if not isinstance(ctx.val(x), Coll) or not isinstance(ctx.val(w), Coll):
            return "x or W is not a value"
        if ctx.dtype_of(x) != torch.bfloat16 or ctx.dtype_of(w) != torch.bfloat16:
            return "x or W is not bf16"
        xs, ws = shape(ctx, x), shape(ctx, w)
        if xs is None or ws is None or not xs or len(ws) != 2 or xs[-1] != ws[1]:
            return f"x {xs} vs W {ws}"
        M, (N, K) = launch_tokens_of(node, len(rows_of(ctx.coll(x))[0])), ws
        route = bf16_gemm_check.default_cublas_route("linear", M, K, N, active_device_name())
        if route is None:
            return f"no captured vLLM-default cuBLAS linear route for M={M}, K={K}, N={N}"
        role = "cublas_splitk_gemm" if route[0] == "splitk" else "gemm_dot"
        if not ctx.vocab.has(role):
            return f"the vocabulary has no {role}"
        return True

    def emit(self, node, ctx):
        from verity_vllm.program.frontend import targets

        x, w = node.args[:2]
        N, K = known(shape(ctx, w))
        rows, lead = rows_of(ctx.coll(x))
        M = launch_tokens_of(node, len(rows))
        kernel, statics = bf16_gemm_check.default_cublas_route("linear", M, K, N, active_device_name())
        DOT = targets.tensor_core_dot(active_target_profile())
        role = "cublas_splitk_gemm" if kernel == "splitk" else "gemm_dot"
        fn = ctx.kind(role, node, K=K, N=N, DOT=DOT, **statics)
        outs = [
            ctx.call(fn, row, ctx.coll(w), node=node, rule=self, name=f"{ctx.hint_name(node)}[{i}]")
            for i, row in enumerate(rows)
        ]
        ctx.define(node, from_rows(outs, lead))
        ctx.bind_weight_role(w, self, "linear.weight", K=K, N=N)
        ctx.record(
            self,
            node,
            {"M": M, "K": K, "N": N, "kernel": kernel, **statics, "DOT": DOT.name},
            emitted=f"{fn.id} x{len(rows)}",
        )


class LlBf16GemmRule(OpRule):
    modes = frozenset({"profile"})
    info = RuleInfo(
        "LlBf16Gemm[vllm-default]",
        1,
        "op-binding",
        applies_to="vllm_iface.ll_bf16_gemm(x, W)",
        preconditions=(
            "bf16 x[M,K] and W[N,K] on cc 9.0",
            "vLLM's default cuteDSL dispatch selects its dotprod or split-K form",
        ),
        evidence_domain="GLM-5.3 BF16 GEMM defaults capture; GO pending its capture-side probe fix",
    )

    def targets(self):
        return {iface.ll_bf16_gemm.default}

    def applies(self, node, ctx):
        if (why := _served_default("router_gemm", None)) is not None:
            return why
        x, w = node.args
        if not isinstance(ctx.val(x), Coll) or not isinstance(ctx.val(w), Coll):
            return "x or W is not a value"
        if ctx.dtype_of(x) != torch.bfloat16 or ctx.dtype_of(w) != torch.bfloat16:
            return "x or W is not bf16"
        xs, ws = shape(ctx, x), shape(ctx, w)
        if xs is None or ws is None or len(xs) != 2 or len(ws) != 2 or xs[1] != ws[1]:
            return f"x {xs} vs W {ws}"
        kernel, _ = targets.router_gemm_tier(active_target_profile(), launch_tokens_of(node, xs[0]), xs[1], ws[0])
        if kernel not in ("dotprod", "splitk"):
            return f"the leaf unexpectedly names the {kernel} route"
        role = "ll_bf16_dotprod" if kernel == "dotprod" else "ll_bf16_splitk"
        if not ctx.vocab.has(role):
            return f"the vocabulary has no {role}"
        return True

    def emit(self, node, ctx):
        from verity_vllm.program.frontend import targets

        x, w = node.args
        rows_n, K = known(shape(ctx, x))
        M, N = launch_tokens_of(node, rows_n), known(shape(ctx, w))[0]
        kernel, statics = targets.router_gemm_tier(active_target_profile(), M, K, N)
        if kernel == "dotprod":
            fn = ctx.kind(
                "ll_bf16_dotprod",
                node,
                N=N,
                K=K,
                FMA=bf16_gemm_check.DEFAULT_LL_BF16_FMA,
                **statics,
            )
        else:
            DOT = targets.tensor_core_dot(active_target_profile())
            fn = ctx.kind("ll_bf16_splitk", node, N=N, K=K, DOT=DOT, **statics)
        rows, lead = rows_of(ctx.coll(x))
        outs = [
            ctx.call(fn, row, ctx.coll(w), node=node, rule=self, name=f"{ctx.hint_name(node)}[{i}]")
            for i, row in enumerate(rows)
        ]
        ctx.define(node, from_rows(outs, lead))
        ctx.bind_weight_role(w, self, "moe.gate.weight", K=K, N=N)
        ctx.record(
            self,
            node,
            {"M": M, "K": K, "N": N, "kernel": kernel, **statics},
            emitted=f"{fn.id} x{rows_n}",
        )


def _f32out_phase(K: int, N: int) -> str:
    """The captured route family of a bf16 -> f32 ``torch.mm(x, W.T, out_dtype=float32)`` at (K, N): ``"f32out"``, a direct call,
    when the shape has captured routes of its own, else ``"router"``, `GateLinear`'s cuBLAS tier, which vLLM dispatches only past
    its cuteDSL tiers.  The two families' captured shapes are disjoint, so a shape binds only in the family it was captured in."""
    return "f32out" if f"f32out {K} {N}" in bf16_gemm_check.CUBLAS_ROUTES["routes"] else "router"


def f32out_route(target, M: int, K: int, N: int) -> tuple[str, str, dict[str, int]] | str:
    """``aten.mm.dtype(x [M,K], W.T, float32)`` at M launch tokens on `target` (a `TargetProfile`): its route family
    (`_f32out_phase`), the role it binds and the route's statics, or why vLLM runs no captured cuBLAS route there."""
    phase = _f32out_phase(K, N)
    kernel, _ = targets.router_gemm_tier(target, M, K, N)
    if phase == "router" and kernel != "cublas":
        return f"vLLM dispatches the {kernel} tier at M={M}, K={K}, N={N}, not aten.mm.dtype"
    route = bf16_gemm_check.default_cublas_route(phase, M, K, N, active_device_name())
    if route is None:
        return f"no captured vLLM-default cuBLAS {phase} route for M={M}, K={K}, N={N}"
    return phase, "cublas_splitk_gemm_f32out" if route[0] == "splitk" else "cublas_gemm_f32out", route[1]


class CublasRouterRule(OpRule):
    modes = frozenset({"profile"})
    info = RuleInfo(
        "CublasRouter[vllm-default]",
        1,
        "op-binding",
        applies_to="aten.mm.dtype(x, W.T, out_dtype=float32): GateLinear's cc 9.0 fallback above 16 tokens, or a direct call",
        preconditions=(
            "x is row-major bf16 [M,K], W.T is the transposed view of row-major bf16 W[N,K], and output is row-major f32 [M,N]",
            ("the shape and M have a captured vLLM-default route (`_f32out_phase`); in the router family, vLLM dispatches the "
            "cuBLAS tier"),
        ),
        evidence_domain="GLM-5.3 BF16 GEMM defaults capture; GO pending its capture-side probe fix",
    )

    def targets(self):
        return {aten.mm.dtype}

    def applies(self, node, ctx):
        if (why := _served_default("bf16_f32out", "cublas")) is not None:
            return why
        if len(node.args) != 3 or node.kwargs or node.args[2] is not torch.float32:
            return f"expected aten.mm.dtype(x, W.T, torch.float32), got args={node.args[2:]} kwargs={node.kwargs}"
        x, wt = node.args[:2]
        if not isinstance(ctx.val(x), Coll) or not isinstance(ctx.val(wt), Coll):
            return "x or W.T is not a value"
        if ctx.dtype_of(x) != torch.bfloat16 or ctx.dtype_of(wt) != torch.bfloat16 or ctx.dtype_of(node) != torch.float32:
            return f"expected bf16 x and W.T with f32 output, got {ctx.dtype_of(x)}, {ctx.dtype_of(wt)} -> {ctx.dtype_of(node)}"
        xs, wts, ys = shape(ctx, x), shape(ctx, wt), shape(ctx, node)
        if xs is None or wts is None or len(xs) != 2 or len(wts) != 2 or xs[1] != wts[0]:
            return f"x {xs} vs W.T {wts}"
        rows_n, K, N = xs[0], xs[1], wts[1]
        if ys != (rows_n, N):
            return f"output {ys}, not {(rows_n, N)}"
        if _strides(x) != (K, 1) or _strides(wt) != (1, K) or _strides(node) != (N, 1):
            return f"noncanonical strides x={_strides(x)}, W.T={_strides(wt)}, output={_strides(node)}"
        route = f32out_route(active_target_profile(), launch_tokens_of(node, rows_n), K, N)
        if isinstance(route, str):
            return route
        if not ctx.vocab.has(route[1]):
            return f"the vocabulary has no {route[1]}"
        return True

    def emit(self, node, ctx):
        x, wt = node.args[:2]
        rows_n, K = known(shape(ctx, x))
        M, N = launch_tokens_of(node, rows_n), known(shape(ctx, wt))[1]
        route = f32out_route(active_target_profile(), M, K, N)
        assert not isinstance(route, str), route  # `applies` refused a launch with no route
        phase, role, statics = route
        kernel = "splitk" if role == "cublas_splitk_gemm_f32out" else "non_split"
        DOT = targets.tensor_core_dot(active_target_profile())
        fn = ctx.kind(role, node, K=K, N=N, DOT=DOT, **statics)
        rows, lead = rows_of(ctx.coll(x))
        w = _untransposed(ctx, wt, K, N, ctx.hint_name(node) + "/W")
        outs = [
            ctx.call(fn, row, w, node=node, rule=self, name=f"{ctx.hint_name(node)}[{i}]")
            for i, row in enumerate(rows)
        ]
        ctx.define(node, from_rows(outs, lead))
        ctx.bind_weight_role(wt, self, "moe.gate.weight" if phase == "router" else "linear.weight", K=K, N=N)
        ctx.record(
            self,
            node,
            {"M": M, "K": K, "N": N, "kernel": kernel, **statics, "DOT": DOT.name},
            emitted=f"{fn.id} x{rows_n}",
        )


__all__ = ["CublasLinearRule", "CublasRouterRule", "LlBf16GemmRule", "f32out_route"]
