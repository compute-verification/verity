"""The MoE block's kernels: the gate, the shared experts and the routed experts, as vLLM launches them."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import ClassVar

from op_circuits.registry import bf16_gemm_check
from operations.activation import gated
from operations.linear import matmul
from operations.moe import combine, experts, ffn, router
from operations.quant import quantize
from verity.circuits.defs import FunctionDefinition, StaticValue

from ..configuration import Configuration, Mode
from ..errors import Refused
from ..model.describe import Model, MoE, expert_block
from ..model.weights import F32_BLOCKS, ScaleLayout, ceil_div
from .kernel import (
    Argument,
    Builder,
    Invocation,
    Kernel,
    Launch,
    Operand,
    Signature,
    ViewRule,
    Window,
    Wired,
    column_runs,
    layer,
    one_call,
    operand,
    parameter,
    relabel,
    tokens,
    whole,
)
from .single_launch import D, P, T, cublas_statics, silu_mul, transposed

FUSED_MOE = "vllm.model_executor.layers.fused_moe.fused_moe.fused_moe_kernel"
PERSISTENT = "vllm.model_executor.determinism.batch_invariant.matmul_kernel_persistent"
LL_BF16 = "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm"
TRTLLM_MOE = "flashinfer.fused_moe.trtllm_fp8_block_scale_moe"
EXPERTS = "experts.routed_experts."
QUANT_GROUP = 128

SHARED_STREAM = "VLLM_DISABLE_SHARED_EXPERTS_STREAM"
TUNED_TILES = "VLLM_TUNED_CONFIG_FOLDER"
ROUTING_SIMULATION = "VLLM_MOE_ROUTING_SIMULATION_STRATEGY"
DEEP_GEMM, DEEP_GEMM_E8M0 = "VLLM_USE_DEEP_GEMM", "VLLM_USE_DEEP_GEMM_E8M0"
GROUPED_TOPK = "VLLM_USE_FUSED_MOE_GROUPED_TOPK"


def _moe(invocation: Invocation, model: Model) -> MoE:
    ffn = layer(model, invocation.layer).ffn
    if not isinstance(ffn, MoE):
        raise Refused("kernel-missing", f"{invocation.module}: layer {invocation.layer} has no MoE block")
    return ffn


@dataclass(frozen=True)
class Tile:
    m: int
    n: int
    k: int
    group: int
    warps: int


INVARIANT_TILE = Tile(m=64, n=64, k=32, group=8, warps=4)
"""`get_default_config` under VLLM_BATCH_INVARIANT, at Triton's default warps."""


@dataclass(frozen=True, kw_only=True)
class PersistentLinear:
    """The batch-invariant persistent matmul at its bf16 default config, for a card with no tuned table."""

    dot: FunctionDefinition

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        (k, n), m, sms = invocation.features, invocation.launch_tokens, configuration.card.sms
        constants = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "HAS_BIAS": False,
                     "NUM_SMS": sms, "A_LARGE": m * k > 2**31, "B_LARGE": k * n > 2**31, "C_LARGE": m * n > 2**31}
        grid = (min(sms, ceil_div(m, 128) * ceil_div(n, 128)),)
        return (one_call(Signature(PERSISTENT, T, writes=("c_ptr",), constants=constants, warps=8, grid=grid), matmul.Matmul,
                         matmul.launch_statics({"kernel": "nosplit"}, depth=k, width=n, step=self.dot),
                         {"x": operand("a_ptr", "x"), "weight": transposed("b_ptr", k, n)},
                         {"out": operand("c_ptr", "y")}, range(m)),)


@dataclass(frozen=True, kw_only=True)
class Router:
    """The gate's GEMM with f32 output by vLLM's GateLinear: the CUTLASS DSL ``ll_bf16`` kernel where ``table``, the
    card's tier of the library's (rows, K, N) dispatch, names one for few rows, else cuBLAS at its recorded route."""

    table: Callable[[int, int, int], tuple[str, dict]]
    dot: FunctionDefinition

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        (k, n), m = invocation.features, invocation.launch_tokens
        kind, statics = self.table(m, k, n)
        if kind == "cublas":
            return (one_call(Signature("aten.mm.dtype", D, writes=(), constants={"out_dtype": "float32"}), matmul.Matmul,
                             cublas_statics("router", invocation, configuration, k, n, self.dot, "f32"),
                             {"x": operand("self", "x"), "weight": transposed("mat2", k, n)}, {"out": operand("return", "y")},
                             range(m)),)
        if kind == "dotprod":
            statics = matmul.launch_statics({"kernel": "dotprod", **statics, "FMA": bf16_gemm_check.DEFAULT_LL_BF16_FMA},
                                            depth=k, width=n, output="f32")
        else:
            statics = matmul.launch_statics({"kernel": "ll_splitk", **statics}, depth=k, width=n, step=self.dot, output="f32")
        return (one_call(Signature(LL_BF16, P, writes=(), constants={"output_dtype": "float32"}), matmul.Matmul, statics,
                         {"x": operand("hidden_states", "x"), "weight": parameter("router_weight", "weight")},
                         {"out": operand("return", "y")}, range(m)),)


@dataclass(frozen=True, kw_only=True)
class SharedExperts:
    """The shared experts' gate-up linear, activation and down linear, on the main stream."""

    VARIABLES: ClassVar[tuple[str, ...]] = (SHARED_STREAM,)
    linear: Kernel
    activation: Kernel

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        stream = configuration.environment.get(SHARED_STREAM)
        if stream != "1":
            raise Refused("kernel-missing", f"{invocation.module}: {SHARED_STREAM} {stream or 'unset'}; the "
                                       "shared experts' own stream leaves their order against the routed experts' launches "
                                       "to the hardware")
        f, h = _moe(invocation, model), model.hidden
        w = f.width * f.shared

        def part(kernel: Kernel, features: tuple[int, int], prefix: str, operands: Mapping[str, str]) -> tuple[Launch, ...]:
            return relabel(kernel.launches(replace(invocation, features=features), model, configuration), prefix, operands)
        built = Builder()
        up = built.add(part(self.linear, (h, 2 * w), "gate_up_proj.", {"y": "gate_up"}))
        mid = built.add(part(self.activation, (2 * w, w), "", {"y": "act"}),
                        {"gate": replace(up["out"], columns=column_runs(0, w)), "up": replace(up["out"], columns=column_runs(w, w))})
        built.add(part(self.linear, (w, h), "down_proj.", {}), {"x": mid["out"]})
        return built.done()


def _quant(k: int, ue8m0: bool, x: Argument | Wired, rows: range | None) -> Launch:
    """vLLM's per-token-group FP8 quantization of rows of width ``k``: ports ``o0`` the values, ``o1`` the scales."""
    constants: dict[str, int | bool | str] = {"group_size": QUANT_GROUP, "eps": "1e-10", "fp8_min": "-448.0", "fp8_max": "448.0", "scale_ue8m0": ue8m0,
                 "dummy_is_scale_transposed": False, "dummy_is_tma_aligned": False}
    out = operand if rows is not None else whole
    return one_call(Signature("_C.per_token_group_fp8_quant.default", D, writes=("output_q", "output_s"),
                              constants=constants), quantize.Quantize,
                    quantize.launch_statics("_C.per_token_group_fp8_quant", k, {"group_size": QUANT_GROUP, "scale_ue8m0": ue8m0}), {"x": x},
                    {"o0": out("output_q", "xq"), "o1": out("output_s", "sx")}, rows)


@dataclass(frozen=True, kw_only=True)
class RoutedExperts:
    """FlashInfer's TRT-LLM block-FP8 MoE, which routes, runs every expert and sums in one call a token."""

    scales: ScaleLayout = F32_BLOCKS

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        f, h, rows = _moe(invocation, model), model.hidden, range(invocation.launch_tokens)
        if f.router != "sigmoid_bias":
            raise Refused("kernel-missing", f"{invocation.module}: TRT-LLM's MoE routes as DeepSeek-V3 does, not by {f.router}")
        statics = {"experts": f.experts, "k": f.topk, "scale": f.scale, "depth": h, "width": f.width, "routine": "trtllm"}
        inputs: dict[str, Argument | Wired] = {
            "logits": operand("routing_logits", "router"), "bias": parameter("routing_bias", "gate.e_score_correction_bias"),
            "x": Wired(launch=0, calls=(0,), port="o0"), "x_scale": Wired(launch=0, calls=(0,), port="o1"),
            **{p: parameter(a, EXPERTS + n) for p, a, n in (
                ("w13", "gemm1_weights", "w13_weight"), ("s13", "gemm1_weights_scale", "w13_weight_scale_inv"),
                ("w2", "gemm2_weights", "w2_weight"), ("s2", "gemm2_weights_scale", "w2_weight_scale_inv"))}}
        return (_quant(h, True, operand("input", "x"), rows),
                one_call(Signature(TRTLLM_MOE, P, writes=(), constants=trtllm_moe_constants(f, configuration)),
                         ffn.ExpertFfn, statics, inputs, {"out": operand("return", "y")}, rows))


TRTLLM_MOE_DEFAULTS: Mapping[str, int | bool | str] = {"activation_type": 3, "do_finalize": True, "norm_topk_prob": True}
"""The arguments of the build's FlashInfer `trtllm_fp8_block_scale_moe` vLLM's block-FP8 path leaves at their defaults
(SwiGLU, the sum finalized, the top-k weights renormalized)."""


def trtllm_moe_constants(f: MoE, configuration: Configuration) -> dict[str, int | bool | str]:
    """What vLLM's TRT-LLM FP8 experts pass for 128-square weight blocks (`_apply_block_scale`): DeepSeek-V3 routing in
    one expert group, DeepSeek FP8 (1), shuffled weights in block-major K layout (2), all experts at the rank, and an
    autotuning bound of the engine's batched tokens, at least FlashInfer's 8192."""
    return {**TRTLLM_MOE_DEFAULTS, "num_experts": f.experts, "local_num_experts": f.experts, "local_expert_offset": 0,
            "top_k": f.topk, "n_group": 1, "topk_group": 1, "intermediate_size": f.width,
            "routed_scaling_factor": repr(float(f.scale)), "routing_method_type": 2, "fp8_quantization_type": 1,
            "use_shuffled_weight": True, "weight_layout": 2,
            "tune_max_num_tokens": max(int(configuration.engine["max_num_batched_tokens"]), 8192)}


@dataclass(frozen=True, kw_only=True)
class TritonExperts:
    """vLLM's Triton experts: the routing, the activation's quantization for FP8 experts, the alignment of pairs to
    tiles (skipped where few pairs spread thin), the gate-up GEMM, the activation (quantized again for FP8), the down
    GEMM weighted by the routing, and the sum over a token's pairs. ``tiles`` are vLLM's tuned tables of block-FP8
    [128, 128] experts by (device name, E, N), as vLLM's files of them are named."""

    VARIABLES: ClassVar[tuple[str, ...]] = (TUNED_TILES, ROUTING_SIMULATION, DEEP_GEMM, DEEP_GEMM_E8M0, GROUPED_TOPK)
    dot: FunctionDefinition
    tiles: Mapping[tuple[str, int, int], Mapping[int, Tile]]
    scales: ScaleLayout = F32_BLOCKS

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        f, c = _moe(invocation, model), configuration
        h, w, e, topk, m = model.hidden, f.width, f.experts, f.topk, invocation.launch_tokens
        block = model.weights.block
        g = 0 if block is None else expert_block(block[0], w, h)
        _settled(invocation, c, bool(g))
        tile = self.tile(c, e, w, m, g)
        pairs = m * topk
        naive = pairs * 4 <= e
        padded = pairs + e * (tile.m - 1)
        em = pairs * tile.m if naive or (pairs < e and pairs * tile.m < padded) else padded
        swap = bool(g) and c.card.capability == (9, 0) and tile.m < 64 and tile.n >= 64
        def statics(k: int, n: int, down: bool) -> dict[str, StaticValue]:
            return experts.launch(routine="triton", capability=c.card.capability, experts=e, depth=k, width=n, block=g or None,
                                  routed_weight=down, tile=(tile.m, tile.n, tile.k, tile.warps), step=None if g else self.dot)

        built = Builder()
        add = built.place

        def gemm(k: int, n: int, inputs: Mapping[str, Argument | Wired], weight: str, down: bool) -> int:
            constants: dict[str, int | bool | str] = {"BLOCK_SIZE_M": tile.m, "BLOCK_SIZE_N": tile.n, "BLOCK_SIZE_K": min(tile.k, g) if g else tile.k,
                         "GROUP_SIZE_M": tile.group, "SPLIT_K": 1, "HAS_BIAS": False, "MUL_ROUTED_WEIGHT": down,
                         "top_k": 1 if down else topk, "SWAP_AB": swap, "USE_TD": False, "compute_type": "bf16",
                         "group_k": g, "group_n": g, "naive_block_assignment": naive, "per_channel_quant": False,
                         "use_fp8_w8a8": bool(g), "use_int8_w8a16": False, "use_int8_w8a8": False}
            weights = {"weight": parameter("b_ptr", EXPERTS + weight)}
            if g:
                weights["weight_scale"] = parameter("b_scale_ptr", EXPERTS + weight + "_scale_inv")
            grid = (ceil_div(em, tile.m) * ceil_div(n, tile.n),)
            return add(one_call(Signature(FUSED_MOE, T, writes=("c_ptr",), constants=constants, warps=tile.warps, grid=grid),
                                experts.ExpertMatmul, statics(k, n, down), {**inputs, **weights},
                                {"out": whole("c_ptr", "pairs")}, None))

        route = add(_route(invocation, f, c))
        ids, pair_weights = Wired(launch=route, calls=(0,), port="o1"), Wired(launch=route, calls=(0,), port="o0")
        if g:
            first = add(_quant(h, True, operand("input", "x"), range(m)))
            x: Mapping[str, Argument | Wired] = {"x": Wired(launch=first, calls=(0,), port="o0"),
                                             "x_scale": Wired(launch=first, calls=(0,), port="o1")}
        else:
            x = {"x": Argument(argument="a_ptr", rows=(Window(start=(0, 0), size=(m, h), order=(0, 1), repeat=topk),),
                          view=ViewRule.ROW_MAJOR, holds=Operand(name="x"))}
        if not naive:
            add(Launch(signature=Signature("_moe_C.moe_align_block_size.default", D,
                                           writes=("sorted_token_ids", "experts_ids", "num_tokens_post_pad"),
                                           constants={"block_size": tile.m, "num_experts": e}), calls=()))
        up = gemm(h, 2 * w, {**x, "expert": ids}, "w13_weight", False)
        silu = add(one_call(Signature("_C.silu_and_mul.default", D, writes=("result",)), gated.GatedActivation, silu_mul(w),
                            {"gate": Wired(launch=up, calls=(0,), port="out", columns=column_runs(0, w, 2 * w, pairs)),
                             "up": Wired(launch=up, calls=(0,), port="out", columns=column_runs(w, w, 2 * w, pairs))},
                            {"out": whole("result", "act")}, None))
        x = {"x": Wired(launch=silu, calls=(0,), port="out")}
        if g:
            second = add(_quant(w, True, x["x"], None))
            x = {"x": Wired(launch=second, calls=(0,), port="o0"), "x_scale": Wired(launch=second, calls=(0,), port="o1")}
        down = gemm(w, h, {**x, "expert": ids, "routed_weight": pair_weights}, "w2_weight", True)
        add(one_call(Signature("_moe_C.moe_sum.default", D, writes=("output",)), combine.ExpertCombine,
                     {"k": topk, "width": h, "routine": "vllm"}, {"parts": Wired(launch=down, calls=(0,), port="out")}, {"out": operand("output", "y")}, range(m)))
        return built.done()

    def tile(self, c: Configuration, e: int, n: int, m: int, g: int) -> Tile:
        """vLLM's `try_get_optimal_moe_config`: the default under batch invariance, else the tuned table's entry at the
        batch size nearest ``m``."""
        if c.mode is Mode.BATCH_INVARIANT:
            return INVARIANT_TILE
        if c.environment.get(TUNED_TILES) is not None:
            raise Refused("kernel-missing", f"{TUNED_TILES} is set: the fused_moe tiles are a file this package "
                                       "does not read")
        table = next((self.tiles[(d, e, n)] for d in c.card.drivers if (d, e, n) in self.tiles), None)
        if table is None or g != QUANT_GROUP:
            raise Refused("kernel-missing", f"no tuned fused_moe table of block-FP8 [128, 128] experts at E={e}, N={n} on "
                                       f"{c.card.sku}")
        return table[min(table, key=lambda size: abs(size - m))]


def _settled(invocation: Invocation, c: Configuration, fp8: bool) -> None:
    """Refused where the configuration leaves the Triton experts' backend, routing or scales to vLLM's defaults."""
    backend = c.engine.get("moe_backend")
    if backend != "triton" and (fp8 or c.mode is not Mode.BATCH_INVARIANT or backend is not None):
        raise Refused("kernel-missing", f"{invocation.module}: the experts' backend is vLLM's choice: moe_backend is {backend!r}, "
                                   "not 'triton'")
    if ROUTING_SIMULATION in c.environment:
        raise Refused("kernel-missing", f"{invocation.module}: {ROUTING_SIMULATION} replaces the routing")
    if not fp8:
        return
    deep_gemm, e8m0 = (c.environment.get(k) for k in (DEEP_GEMM, DEEP_GEMM_E8M0))
    if deep_gemm not in ("0", "1") or e8m0 not in ("0", "1"):
        raise Refused("kernel-missing", f"{invocation.module}: {DEEP_GEMM} and {DEEP_GEMM_E8M0} decide the activation "
                                   f"scales; each must be stated 0 or 1 (are {deep_gemm!r}, {e8m0!r})")
    if deep_gemm != "1" or e8m0 != "1" or "deep_gemm" not in c.build.libraries:
        raise Refused("kernel-missing", f"{invocation.module}: without DeepGEMM's UE8M0 scales vLLM fuses the activation with its "
                                   "quantization, and that fused activation quantization has no circuit")


def _route(invocation: Invocation, f: MoE, c: Configuration) -> Launch:
    """The routing: ports ``o0`` each pair's weight, ``o1`` its expert."""
    m, rows = invocation.launch_tokens, range(invocation.launch_tokens)
    outs = ("topk_weights", "topk_indices") if f.router == "softmax" else ("return.0", "return.1")
    outputs = {"o0": operand(outs[0], "weights"), "o1": operand(outs[1], "ids")}
    if f.router == "softmax":
        if f.experts & (f.experts - 1) or f.experts > 512:
            raise Refused("kernel-missing", f"{invocation.module}: topk_softmax over {f.experts} experts takes another kernel")
        if m > tokens(invocation):
            raise Refused("kernel-missing", f"{invocation.module}: topk_softmax routes the {m - tokens(invocation)} padding rows by "
                                       "its is_padding mask, which no Definition computes")
        return one_call(Signature("_moe_C.topk_softmax.default", D,
                                  writes=("topk_weights", "topk_indices", "token_expert_indices"),
                                  constants={"renormalize": f.renormalize}), router.ExpertRouter,
                        router.router_launch("topk_softmax", f.experts, m, f.topk, f.renormalize),
                        {"logits": operand("gating_output", "router")}, outputs, rows)
    fused = c.environment.get(GROUPED_TOPK)
    try:
        statics = router.router_launch("grouped_topk", f.experts, m, f.topk, f.renormalize, f.scale)
    except ValueError:
        statics = None
    if fused != "1" or statics is None:
        raise Refused("kernel-missing", f"{invocation.module}: the sigmoid router has a circuit only as the fused, renormalizing "
                                   f"grouped_topk at a pinned kernel; {GROUPED_TOPK} is {fused!r}")
    constants: dict[str, int | bool | str] = {"n_group": 1, "topk_group": 1, "topk": f.topk, "renormalize": True,
                 "routed_scaling_factor": str(f.scale), "scoring_func": 1}
    return one_call(Signature("_moe_C.grouped_topk.default", D, writes=(), constants=constants), router.ExpertRouter,
                    statics,
                    {"logits": operand("scores", "router"), "bias": parameter("bias", "gate.e_score_correction_bias")},
                    outputs, rows)
