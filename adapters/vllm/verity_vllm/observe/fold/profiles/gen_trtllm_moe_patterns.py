"""The block-FP8 shared-expert MoE scope where vLLM serves the routed experts with FlashInfer's TRT-LLM fused MoE
(`TrtLlmFp8ExpertsMonolithic`, GLM-5.3 on cc 10.x at its defaults): `vllm.moe_forward_shared` folds, in log order, to

  the gate              `aten.mm.dtype(hidden, W.T, f32)` (cuBLAS)  -> the device pin's f32-output route (`scope_gate`); at
                        most 16 tokens the cuteDSL `ll_bf16_gemm` tier -> the target's ll_bf16 Definition (`served_gate_spec`)
  the shared expert     `per_token_group_fp8_quant_packed` + `fp8_gemm_nt_op` (gate_up), `_C.silu_and_mul`, the same (down)
                        -> the dense block-FP8 linear's Definitions (`fp8.PackedFp8GroupQuant`, `fp8.DeepGemmMxf8Gemm`),
                        writing the op's first output
  the prepare step      `per_token_group_fp8_quant(hidden, scale_ue8m0)`  -> `Fp8GroupQuantUe8m0_v1{H,128}`
  the routed experts    `flashinfer.fused_moe.trtllm_fp8_block_scale_moe` (the capture's Python entry)
                        -> `MoeFfnTrtllm_v1{E,TOPK,SCALE,H,I}` per token, writing the op's second output

and everything else in the scope, the transposed scale copy and the workspaces among it, is glue (moves and allocs).  The
weights reach the call as vLLM stores them for it: w31 order, `shuffle_matrix_a`'s row map at epilogue tile 64 (16-row blocks,
row 2a + p of a block at a + 8p) and BlockMajorK ([E, K/128, rows, 128]); `logical_weight` reads them back in row-major
[E][rows][K] order through a strided view, so the Definition reads the checkpoint's w31 rows.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from verity.circuits.defs import bind

from verity_vllm.definitions.registry import cublas_bf16, trtllm_moe_routed
from verity_vllm.observe.events import ViewDesc
from verity_vllm.observe.fold.patterns import (
    SiluAndMul,
    as_float,
    bound_args,
    find_descendants,
    is_row_major,
    op_name,
    target_of,
    unsupported,
)
from verity_vllm.observe.fold.patterns.fp8 import (
    DeepGemmMxf8Gemm,
    PackedFp8GroupQuant,
    PerTokenGroupFp8Quant,
)
from verity_vllm.observe.fold.patterns.target import record_device
from verity_vllm.observe.fold.profiles.gen_shared_moe_patterns import (
    GATE_CUBLAS,
    SHARED_OP,
    scope_gate,
    scope_group,
    scope_hidden,
    served_gate_spec,
)
from verity_vllm.observe.fold.resolver import (
    Compute,
    PerRow,
    Resolution,
    Shared,
    StepContext,
    Unsupported,
    whole_view,
)
from verity_vllm.observe.fold.tree import TreeNode
from verity_vllm.program.frontend import targets as T

TRTLLM_OP = "py.trtllm_fp8_block_scale_moe.default"
EXPERTS_ROLE, EXPERTS_KERNEL = "fp8_moe_experts", "trtllm_moe"
BLOCK = 128
#: `shuffle_matrix_a` at epilogue tile 64: rows move within blocks of 16
SHUFFLE_ROWS = 16
#: FlashInfer's enums as vLLM passes them: RoutingMethodType.DeepSeekV3, WeightLayout.BlockMajorK, Fp8QuantizationType.DeepSeekFp8
DEEPSEEK_V3, BLOCK_MAJOR_K, DEEPSEEK_FP8 = 2, 2, 1


def logical_weight(v: ViewDesc, E: int, N: int, K: int) -> ViewDesc | None:
    """The stored [E, K/128, N, 128] e4m3 weight as the [E][N][K] rows it holds: row n = 16b + 2a + p sits at stored row 16b + a + 8p,
    column k = 128kb + j at block kb, offset j.  None unless `v` is that contiguous stored tensor."""
    if v.dtype != "float8_e4m3fn" or N % SHUFFLE_ROWS or K % BLOCK or v.shape != (E, K // BLOCK, N, BLOCK) \
            or tuple(v.strides) != (K * N, N * BLOCK, BLOCK, 1):
        return None
    half = SHUFFLE_ROWS // 2
    return ViewDesc(v.alloc, v.offset, (E, N // SHUFFLE_ROWS, half, 2, K // BLOCK, BLOCK),
                    (K * N, SHUFFLE_ROWS * BLOCK, BLOCK, half * BLOCK, N * BLOCK, 1), v.dtype, v.device)


def _enum(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, dict) and isinstance(v.get("$repr"), str) and v["$repr"].rstrip(">").split(":")[-1].strip().isdecimal():
        return int(v["$repr"].rstrip(">").split(":")[-1].strip())
    return None


def _contig(v: Any, shape: tuple[int, ...], dtype: str) -> bool:
    return isinstance(v, ViewDesc) and v.shape == shape and v.dtype == dtype and is_row_major(v)


def served_router_gate(ctx: StepContext):
    """The gate's bf16 x bf16 -> f32 Definition: on the cuBLAS tier from the record device's pinned f32-output route, None where the
    target registers no cuBLAS ``bf16_f32out`` or where the pin has no route at (M, K, N); on the cuteDSL tier `served_gate_spec`'s."""
    from verity_vllm.definitions.registry import bf16_gemm_check
    from verity_vllm.program.frontend.rules.vllm_bindings.observations import (
        active_device_name,
    )

    def spec(K: int, N: int, M: int, tier: str):
        tp = target_of(ctx)[0]
        if tier != GATE_CUBLAS:
            return served_gate_spec(tp, K, N, M, tier)
        if T.kernel_refusal(tp, "bf16_f32out", "cublas") is not None:
            return None
        try:
            route = bf16_gemm_check.default_cublas_route("router", M, K, N, active_device_name() or record_device(ctx))
        except KeyError:
            return None
        if route is None:
            return None
        dot = T.tensor_core_dot(tp)
        if route[0] == "splitk":
            return bind(cublas_bf16.CublasSplitKGemmF32OutWord, K=K, N=N, DOT=dot, **route[1]), ("gemm", "splitK")
        return bind(cublas_bf16.GemmF32OutWord, K=K, N=N, DOT=dot), ("gemm",)
    return spec


@dataclass
class MoEFusedSharedExpertsTrtllm:
    """The module docstring's Group.  `config` carries NUM_EXPERTS, TOPK, H, I, SHARED_I and ROUTED_SCALING_FACTOR.  Matches only a
    scope holding the TRT-LLM call, so a scope of another experts kernel falls through to its own pattern."""

    config: dict[str, Any]
    name: str = "moe.fused_shared_experts.trtllm"

    def match(self, node: TreeNode, ctx: StepContext) -> Resolution | None:
        if node.is_triton or op_name(node.op) != SHARED_OP:
            return None
        calls = find_descendants(node, lambda n: not n.is_triton and n.op == TRTLLM_OP)
        if not calls:
            return None
        if (why := T.kernel_refusal(target_of(ctx)[0], EXPERTS_ROLE, EXPERTS_KERNEL)) is not None:
            return unsupported(node, why)
        C = self.config
        keys = ("NUM_EXPERTS", "TOPK", "H", "I", "SHARED_I")
        if not all(isinstance(C.get(k), int) for k in keys) or as_float(C.get("ROUTED_SCALING_FACTOR")) is None:
            return unsupported(node, "profile config lacks NUM_EXPERTS / TOPK / H / I / SHARED_I / ROUTED_SCALING_FACTOR",
                               config={k: C.get(k) for k in (*keys, "ROUTED_SCALING_FACTOR")})
        io = scope_hidden(node, ctx, C["H"])
        if isinstance(io, Unsupported):
            return io
        hidden, outs = io

        def ops(name: str) -> list[TreeNode]:
            return sorted(find_descendants(node, lambda n: not n.is_triton and op_name(n.op) == name and not _inside(n, calls)),
                          key=lambda n: n.id)

        qps, mms, silus, gates, quants = (ops("per_token_group_fp8_quant_packed"), ops("fp8_gemm_nt_op"), ops("silu_and_mul"),
                                          ops("mm"), ops("per_token_group_fp8_quant"))
        counts = {"per_token_group_fp8_quant_packed": len(qps), "fp8_gemm_nt_op": len(mms), "silu_and_mul": len(silus), "mm": len(gates),
                  "per_token_group_fp8_quant": len(quants), TRTLLM_OP: len(calls)}
        if counts != {"per_token_group_fp8_quant_packed": 2, "fp8_gemm_nt_op": 2, "silu_and_mul": 1, "mm": counts["mm"],
                      "per_token_group_fp8_quant": 1, TRTLLM_OP: 1} or len(gates) > 1:
            return unsupported(node, f"{SHARED_OP} scope does not have the TRT-LLM shared-expert shape (<=1 mm, 2 packed quants, 2 "
                                     f"fp8_gemm_nt_op, 1 silu_and_mul, 1 per_token_group_fp8_quant, 1 {TRTLLM_OP})", counts=counts)
        call, quant = calls[0], quants[0]
        hint = node.enter.module or "mlp.experts"
        parts: list[tuple[int, Any]] = []
        for n, pat in ((qps[0], PackedFp8GroupQuant()), (mms[0], DeepGemmMxf8Gemm()), (silus[0], SiluAndMul()),
                       (qps[1], PackedFp8GroupQuant()), (mms[1], DeepGemmMxf8Gemm())):
            r = pat.match(n, ctx)
            if not isinstance(r, Compute):
                return unsupported(node, f"the shared expert's {op_name(n.op)} did not resolve", child_id=n.id,
                                   child_reason=getattr(r, "reason", None), child_detail=getattr(r, "detail", None))
            parts.append((n.id, dataclasses.replace(r, hint=f"{hint}/shared/{op_name(n.op)}", pattern=self.name)))
        down = whole_view(parts[-1][1].outputs[0])
        if down.alloc != outs[0].alloc:
            return unsupported(node, "the shared expert's down GEMM does not write the op's first output", down=repr(down), shared=repr(outs[0]))
        routed = self._routed(node, ctx, call, quant, hidden, outs[1], hint)
        if isinstance(routed, Unsupported):
            return routed
        parts += routed
        a = bound_args(call)
        gate = scope_gate(node, ctx, gates[0] if gates else None, mms[0], "trtllm_fp8_block_scale_moe", a.get("routing_logits"),
                          _root(ctx, a.get("routing_bias")), hidden, hint, C["NUM_EXPERTS"], C["H"], served_router_gate(ctx), self.name)
        if isinstance(gate, Unsupported):
            return gate
        parts.append(gate)
        kernels = [*qps, *mms, *silus, quant, call, *gates]
        return scope_group(node, ctx, kernels, parts, hint, self.name)

    def _routed(self, node: TreeNode, ctx: StepContext, call: TreeNode, quant: TreeNode, hidden: ViewDesc, routed_out: ViewDesc,
                hint: str) -> list[tuple[int, Any]] | Unsupported:
        """The prepare step's quant and the TRT-LLM call as one `MoeFfnTrtllm_v1` per token."""
        C = self.config
        E, TOPK, H, INTER, M = C["NUM_EXPERTS"], C["TOPK"], C["H"], C["I"], hidden.shape[0]
        rsf = float(as_float(C["ROUTED_SCALING_FACTOR"]) or 0.0)
        qr = PerTokenGroupFp8Quant(group=BLOCK).match(quant, ctx)
        if not isinstance(qr, Compute) or qr.spec.bindings.get("K") != H:
            return unsupported(node, "the routed input's per_token_group_fp8_quant did not resolve as Fp8GroupQuantUe8m0_v1{H,128}",
                               child_id=quant.id, child_reason=getattr(qr, "reason", None))
        xq, xs = whole_view(qr.outputs[0]), whole_view(qr.outputs[1])
        if whole_view(qr.operands[0]).alloc != hidden.alloc or not quant.id < call.id:
            return unsupported(node, "the routed input quant does not read hidden_states before the TRT-LLM call")
        a = bound_args(call)
        want = {"num_experts": E, "top_k": TOPK, "intermediate_size": INTER, "local_expert_offset": 0, "local_num_experts": E,
                "use_shuffled_weight": True, "do_finalize": True, "num_fused_shared_experts": 0}
        got = {k: a.get(k) for k in want} | {"num_fused_shared_experts": a.get("num_fused_shared_experts") or 0}
        enums = {"routing_method_type": (_enum(a.get("routing_method_type")), DEEPSEEK_V3),
                 "weight_layout": (_enum(a.get("weight_layout")), BLOCK_MAJOR_K),
                 "fp8_quantization_type": (_enum(a.get("fp8_quantization_type")), DEEPSEEK_FP8)}
        unset = {k: a.get(k) for k in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit", "gemm1_lora_delta") if a.get(k) is not None}
        if got != want or any(g != w for g, w in enums.values()) or unset or as_float(a.get("routed_scaling_factor")) != rsf \
                or a.get("n_group") not in (0, 1, None) or a.get("topk_group") not in (0, 1, None):
            return unsupported(node, "the TRT-LLM call is not DeepSeekV3 routing at one group with shuffled BlockMajorK DeepSeek-FP8 "
                                     "weights, finalized, at the profile's experts, top-k, intermediate size and routed scaling factor",
                               observed={**got, **{k: g for k, (g, _) in enums.items()}, "unset": unset,
                                         "routed_scaling_factor": a.get("routed_scaling_factor"), "n_group": a.get("n_group"),
                                         "topk_group": a.get("topk_group")})
        logits, bias, x, xst = a.get("routing_logits"), a.get("routing_bias"), a.get("hidden_states"), a.get("hidden_states_scale")
        w13, s13, w2, s2 = a.get("gemm1_weights"), a.get("gemm1_weights_scale"), a.get("gemm2_weights"), a.get("gemm2_weights_scale")
        if not (_contig(logits, (M, E), "float32") and _contig(bias, (E,), "float32") and isinstance(x, ViewDesc)
                and (x.alloc, x.offset, x.shape) == (xq.alloc, xq.offset, xq.shape) and _contig(xst, (H // BLOCK, M), "float32")
                and xs.shape == (M, H // BLOCK)):
            return unsupported(node, "the TRT-LLM call does not read f32 [M,E] logits, the f32 [E] bias, and the prepare quant's rows and "
                                     "transposed scales", logits=repr(logits), bias=repr(bias), x=repr(x), xq=repr(xq),
                               hidden_states_scale=repr(xst))
        if not self._scale_copy(node, call, xs, xst):
            return unsupported(node, "hidden_states_scale is not the prepare quant's scales transposed",
                               scales=repr(xs), hidden_states_scale=repr(xst))
        lw13 = logical_weight(w13, E, 2 * INTER, H) if isinstance(w13, ViewDesc) else None
        lw2 = logical_weight(w2, E, H, INTER) if isinstance(w2, ViewDesc) else None
        if lw13 is None or lw2 is None or not _contig(s13, (E, 2 * INTER // BLOCK, H // BLOCK), "float32") \
                or not _contig(s2, (E, H // BLOCK, INTER // BLOCK), "float32"):
            return unsupported(node, "the expert weights are not the stored shuffled BlockMajorK stacks with [E, N/128, K/128] f32 scales",
                               w13=repr(w13), s13=repr(s13), w2=repr(w2), s2=repr(s2))
        names = [_root(ctx, v) for v in (w13, s13, w2, s2)]
        if any(n is None for n in names) or _root(ctx, bias) is None:
            return unsupported(node, "the expert weights, scales or routing bias are not checkpoint parameters (weight Roots)", roots=names)
        out = call.output_views()
        y = out[0] if len(out) == 1 else None
        if not (isinstance(y, ViewDesc) and y.shape == (M, H) and y.dtype == "bfloat16" and is_row_major(y) and y.alloc == routed_out.alloc):
            return unsupported(node, "the TRT-LLM call does not return the op's second output as a row-major bf16 [M,H] view",
                               out=[repr(v) for v in out], routed=repr(routed_out))
        spec = bind(trtllm_moe_routed.MoeFfnTrtllm, E=E, TOPK=TOPK, SCALE=rsf, H=H, I=INTER)
        c = Compute(spec, M, (PerRow(logits), Shared(bias), PerRow(xq), PerRow(xs), Shared(lw13), Shared(s13), Shared(lw2), Shared(s2)),
                    (PerRow(y),), (call.id,), hint=f"{hint}/routed", kernels=("trtllm_fp8_block_scale_moe",),
                    attribution=tuple(ctx.start.rows), pattern=self.name, roots=(None, _root(ctx, bias), None, None, *names))
        return [(quant.id, dataclasses.replace(qr, hint=f"{hint}/routed_input_quant", pattern=self.name)), (call.id, c)]

    @staticmethod
    def _scale_copy(node: TreeNode, call: TreeNode, xs: ViewDesc, xst: ViewDesc) -> bool:
        """`xst` is `xs` read transposed: the view itself (one token's `t()` is already contiguous, so vLLM's `contiguous()` copies
        nothing), or some in-scope move before the call writes it from that view."""
        if (xst.alloc, xst.offset, xst.shape, tuple(xst.strides)) == (xs.alloc, xs.offset, (xs.shape[1], xs.shape[0]),
                                                                      (xs.strides[1], xs.strides[0])):
            return True
        for n in node.walk():
            if n is node or n.is_triton or n.id >= call.id or op_name(n.op) not in ("contiguous", "clone", "copy_"):
                continue
            src = bound_args(n).get("self", bound_args(n).get("src"))
            dst = next(iter(n.output_views()), None)
            if isinstance(src, ViewDesc) and isinstance(dst, ViewDesc) and dst.alloc == xst.alloc and src.alloc == xs.alloc \
                    and src.shape == (xs.shape[1], xs.shape[0]) and tuple(src.strides) == (xs.strides[1], xs.strides[0]) \
                    and src.offset == xs.offset:
                return True
        return False


def _inside(n: TreeNode, roots: list[TreeNode]) -> bool:
    return any(n is not r and any(n is d for d in r.walk()) for r in roots)


def _root(ctx: StepContext, v: Any) -> str | None:
    if not isinstance(v, ViewDesc):
        return None
    w = [r for r in ctx.roots_of(v) if r.role == "weight"]
    return w[0].name if w else None


__all__ = ["EXPERTS_KERNEL", "EXPERTS_ROLE", "MoEFusedSharedExpertsTrtllm", "TRTLLM_OP", "logical_weight", "served_router_gate"]
