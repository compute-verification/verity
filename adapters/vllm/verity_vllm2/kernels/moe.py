"""The mixture-of-experts kernels: the router, the routed experts and the shared experts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from op_circuits.registry import act, b1, bf16_gemm_check, cublas_bf16, deepgemm, fp8_moe, ll_bf16
from op_circuits.registry import moe as M
from op_circuits.registry import fp8_moe_experts as F
from op_circuits.registry.trtllm_moe_routed import MoeFfnTrtllm
from verity.circuits.defs import FunctionDefinition

from ..configuration import Configuration, Mode
from ..errors import Refused
from ..model.describe import Model, MoE
from .kernel import (
    Arg,
    Builder,
    Call,
    Entry,
    Kernel,
    Launch,
    Operand,
    Parameter,
    Shape,
    Signature,
    ViewRule,
    Window,
    Wired,
    layer,
    relabel,
    tokens,
)
from .single import cublas_route, o, p

GROUP = 128
"""The block-FP8 group of the routed experts' input quantization."""
SHARED_STREAM_PIN = "VLLM_DISABLE_SHARED_EXPERTS_STREAM"
"""The environment variable that keeps the shared experts on the main stream, so their order against the routed
experts is vLLM's, not the hardware's."""
LL_BF16_GEMM = "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm"
FUSED_MOE = "vllm.model_executor.layers.fused_moe.fused_moe.fused_moe_kernel"
EXPERTS = "experts.routed_experts."


def _launch(symbol: str, entry: Entry, writes: tuple[str, ...], definition: FunctionDefinition, statics: dict[str, object],
            inputs: Mapping[str, Arg | Wired], outputs: dict[str, Arg], rows: range | None, *,
            constants: Mapping[str, int | bool | str] | None = None, warps: int | None = None,
            grid: tuple[int, ...] = ()) -> Launch:
    return Launch(signature=Signature(symbol=symbol, entry=entry, constants=constants or {}, warps=warps, grid=grid,
                                      writes=writes, scratch=(), hardware_order=None),
                  calls=(Call(definition=definition, statics=statics, inputs=inputs, outputs=outputs, rows=rows),))


def _add(b: Builder, launch: Launch) -> dict[str, Wired]:
    """Appends one launch whose `Wired` inputs already name launches of ``b``."""
    return b.add((launch,), {k: v for c in launch.calls for k, v in c.inputs.items() if isinstance(v, Wired)})


def transposed(argument: str, k: int, n: int, name: str = "weight") -> Arg:
    """A [n, k] weight passed as its transposed view [k, n], read back in the weight's own order."""
    return Arg(argument=argument, rows=(Window(start=(0, 0), size=(k, n), order=(1, 0), repeat=1),),
               view=ViewRule.ROW_MAJOR, holds=Parameter(name=name))


def moe(model: Model, shape: Shape) -> MoE:
    ffn = layer(model, shape).ffn
    if not isinstance(ffn, MoE):
        raise Refused("no-kernel", f"layer {shape.layer} has no routed experts")
    return ffn


@dataclass(frozen=True, kw_only=True)
class Router:
    """The gate's f32 logits over the experts: vLLM's `GateLinear` tier at the launch's rows, its low-latency kernels up
    to `bf16_gemm_check.LL_MAX_M` rows and cuBLAS's f32 output past them. ``tier`` names the library's table for the
    card's family, ``dot`` its bf16 tensor-core step."""

    tier: str
    dot: FunctionDefinition

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        n, k, m = moe(model, shape).experts, model.hidden, shape.launch_tokens
        kind, statics = {"sm90": bf16_gemm_check.dispatch_sm90, "sm100f": bf16_gemm_check.dispatch_sm100f}[self.tier](m, k, n)
        every = range(m)
        ll = {"x": o("hidden_states", "x"), "w": p("router_weight", "weight")}
        if kind == "dotprod":
            return (_launch(LL_BF16_GEMM, Entry.PYTHON, ("return",), ll_bf16.LlBf16DotprodGemmWord,
                            {"N": n, "K": k, **statics, "FMA": bf16_gemm_check.DEFAULT_LL_BF16_FMA}, ll,
                            {"out": o("return", "y")}, every),)
        if kind == "splitk":
            return (_launch(LL_BF16_GEMM, Entry.PYTHON, ("return",), ll_bf16.LlBf16SplitKGemmWord,
                            {"N": n, "K": k, **statics, "DOT": self.dot}, ll, {"out": o("return", "y")}, every),)
        if kind != "cublas":
            raise Refused("no-kernel", f"{shape.module}: GateLinear's tier {kind!r} is none this package lifts")
        route, split = cublas_route("router", shape, configuration, k, n)
        mm = {"x": o("self", "x"), "w": transposed("mat2", k, n)}
        f32 = {"out_dtype": "torch.float32"}
        if route == "splitk":
            return (_launch("aten.mm.dtype", Entry.DISPATCHER, (), cublas_bf16.CublasSplitKGemmF32OutWord,
                            {"K": k, "N": n, "SPLIT_K": split["SPLIT_K"], "DOT": self.dot}, mm, {"out": o("return", "y")},
                            every, constants=f32),)
        return (_launch("aten.mm.dtype", Entry.DISPATCHER, (), cublas_bf16.GemmF32OutWord, {"K": k, "N": n, "DOT": self.dot},
                        mm, {"out": o("return", "y")}, every, constants=f32),)


PERSISTENT_MATMUL = "vllm.model_executor.determinism.batch_invariant.matmul_kernel_persistent"


@dataclass(frozen=True, kw_only=True)
class PersistentLinear:
    """`F.linear` of bf16 rows without bias under batch invariance: vLLM's persistent Triton matmul at its default bf16
    tile, on a card with no tuned table, one program an SM at most. The router's gate and the logits use it."""

    dot: FunctionDefinition

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        k, n = shape.features
        m, c = shape.launch_tokens, configuration
        major, minor = c.card.capability
        if major in (9, 10) or (major, minor) == (8, 9):
            raise Refused("no-kernel", f"{shape.module}: the persistent matmul's tuned table for cc {major}.{minor} "
                                       "is not lifted")
        large = 2 ** 31
        constants = {"A_LARGE": m * k > large, "BLOCK_SIZE_K": 64, "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128,
                     "B_LARGE": k * n > large, "C_LARGE": m * n > large, "GROUP_SIZE_M": 8, "HAS_BIAS": False,
                     "NUM_SMS": c.card.sms}
        return (_launch(PERSISTENT_MATMUL, Entry.TRITON, ("c_ptr",), b1.GemmV2, {"K": k, "N": n, "DOT": self.dot},
                        {"x": o("a_ptr", "x"), "w": transposed("b_ptr", k, n)}, {"out": o("c_ptr", "y")}, range(m),
                        constants=constants, warps=8, grid=(min(c.card.sms, _cdiv(m, 128) * _cdiv(n, 128)),)),)


@dataclass(frozen=True, kw_only=True)
class Tile:
    """A `fused_moe_kernel` launch configuration: its block sizes, group and warps."""

    m: int
    n: int
    k: int
    group: int
    warps: int


INVARIANT_TILE = Tile(m=64, n=64, k=32, group=8, warps=4)
"""`get_default_config` under batch invariance, at Triton's default four warps (the config names none)."""

QUANT_CONSTANTS: dict[str, int | bool | str] = {"dummy_is_scale_transposed": False, "dummy_is_tma_aligned": False, "eps": "1e-10",
                   "fp8_max": "448.0", "fp8_min": "-448.0", "scale_ue8m0": True}
"""`per_token_group_quant_fp8`'s arguments for the routed experts' e4m3 activations with DeepGEMM's UE8M0 scales."""


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _softmax_vpt(experts: int) -> int:
    """`topkGating`'s values a thread for bf16 logits over a power of two of experts (16-byte loads, 32 lanes)."""
    elements = min(16, 2 * experts) // 2
    return max(1, experts // (elements * 32)) * elements


@dataclass(frozen=True, kw_only=True)
class TritonExperts:
    """vLLM's Triton fused MoE (`TritonExperts`, the modular kernel without overlap): the routing launch over the
    gate's logits, the input's group quantization where the experts are block-FP8, the block schedule (none where each
    pair gets its own block), the gate-up GEMM over each token's routed pairs, the activation, its quantization, the
    down GEMM weighting each pair, and the sum over a token's pairs. ``dot`` is the bf16 experts' tensor-core step;
    ``tiles`` vLLM's tuned tables for block-FP8 [128, 128] experts, by (the card's driver name, experts, an expert's
    width at the rank), each keyed by the launch's rows: the launch takes the nearest key, the smaller on a tie."""

    dot: FunctionDefinition
    tiles: Mapping[tuple[str, int, int], Mapping[int, Tile]]

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        e, h, m, c = moe(model, shape), model.hidden, shape.launch_tokens, configuration
        where = f"layer {shape.layer}: Triton fused MoE"
        block = model.weights.block
        tile = self._tile(e, m, c, block, self.tiles, where)
        b, every = Builder(), range(m)
        pairs = e.topk * m
        select = _add(b, self._select(e, shape, c, where))
        if block is not None:
            g = block[1]
            if not self._e8m0(c):
                raise Refused("no-kernel", f"{where}: DeepGEMM's UE8M0 scales not stated used (VLLM_USE_DEEP_GEMM, "
                                           "VLLM_USE_DEEP_GEMM_E8M0, the deep_gemm library); the fused activation "
                                           "quantization is not lifted")
            q = _add(b, _launch("_C.per_token_group_fp8_quant.default", Entry.DISPATCHER, ("output_q", "output_s"),
                                deepgemm.Fp8GroupQuantUe8m0, {"K": h, "G": g}, {"x": o("input", "x")},
                                {"x_q": o("output_q", "x_q"), "x_s": o("output_s", "x_s")}, every,
                                constants={**QUANT_CONSTANTS, "group_size": g}))
        naive = pairs * 4 <= e.experts
        if naive:
            em = pairs * tile.m
        else:
            em = pairs + e.experts * (tile.m - 1)
            if pairs < e.experts:
                em = min(pairs * tile.m, em)
            b.add((Launch(signature=Signature(
                symbol="_moe_C.moe_align_block_size.default", entry=Entry.DISPATCHER,
                constants={"block_size": tile.m, "num_experts": e.experts}, warps=None, grid=(),
                writes=("sorted_token_ids", "experts_ids", "num_tokens_post_pad"), scratch=(), hardware_order=None),
                calls=()),))
        em13 = min(em, pairs * tile.m) if not naive and m < tile.m else em
        em2 = min(em, pairs * tile.m) if not naive and pairs < tile.m else em
        swap = block is not None and c.card.capability == (9, 0) and tile.m < 64 and tile.n >= 64
        width = 2 * e.width

        def launch(second: bool, calls: Call, grid: int) -> Launch:
            constants: dict[str, int | bool | str] = {"BLOCK_SIZE_K": min(tile.k, *block) if block else tile.k, "BLOCK_SIZE_M": tile.m,
                         "BLOCK_SIZE_N": tile.n, "GROUP_SIZE_M": tile.group, "HAS_BIAS": False,
                         "MUL_ROUTED_WEIGHT": second, "SPLIT_K": 1, "SWAP_AB": swap, "USE_TD": False,
                         "compute_type": "bf16", "group_k": block[1] if block else 0, "group_n": block[0] if block else 0,
                         "naive_block_assignment": naive, "per_channel_quant": False, "top_k": 1 if second else e.topk,
                         "use_fp8_w8a8": block is not None, "use_int8_w8a16": False, "use_int8_w8a8": False}
            return Launch(signature=Signature(symbol=FUSED_MOE, entry=Entry.TRITON, constants=constants, warps=tile.warps,
                                              grid=(grid,), writes=("c_ptr",), scratch=(), hardware_order=None),
                          calls=(calls,))

        def repeated(argument: str, columns: int, name: str) -> Arg:
            """Each token's row once for each of its routed pairs."""
            return Arg(argument=argument, rows=(Window(start=(0, 0), size=(m, columns), order=(0, 1), repeat=e.topk),),
                       view=ViewRule.ROW_MAJOR, holds=Operand(name=name))

        ids, weights = select["ids"], select["weights"]
        grid13, grid2 = _cdiv(em13, tile.m) * _cdiv(width, tile.n), _cdiv(em2, tile.m) * _cdiv(h, tile.n)
        if block is not None:
            dot = fp8_moe.sm90_dot(tile.m, tile.n, tile.warps, swap)
            fp8 = {"E": e.experts, "G": block[1], "KB": min(tile.k, *block), "SWAP": swap, "DOT": dot}
            up = _add(b, launch(False, Call(
                definition=F.MoeExpertFp8Gemm, statics={**fp8, "K": h, "N": width},
                inputs={"xq": q["x_q"], "sx": q["x_s"], "e": ids, "w": p("b_ptr", EXPERTS + "w13_weight"),
                        "ws": p("b_scale_ptr", EXPERTS + "w13_weight_scale_inv")},
                outputs={"out": o("c_ptr", "gu")}, rows=None), grid13))
        else:
            up = _add(b, launch(False, Call(
                definition=M.MoeExpertGemmV2, statics={"E": e.experts, "K": h, "N": width, "DOT": self.dot},
                inputs={"x": repeated("a_ptr", h, "x"), "e": ids, "w": p("b_ptr", EXPERTS + "w13_weight")},
                outputs={"out": o("c_ptr", "gu")}, rows=None), grid13))
        mid = _add(b, _launch("_C.silu_and_mul.default", Entry.DISPATCHER, ("result",), act.SiluMul, {"I": e.width},
                              {"gu": up["out"]}, {"out": o("result", "m")}, None))
        if block is not None:
            q2 = _add(b, _launch("_C.per_token_group_fp8_quant.default", Entry.DISPATCHER, ("output_q", "output_s"),
                                 deepgemm.Fp8GroupQuantUe8m0, {"K": e.width, "G": block[1]}, {"x": mid["out"]},
                                 {"x_q": o("output_q", "m_q"), "x_s": o("output_s", "m_s")}, None,
                                 constants={**QUANT_CONSTANTS, "group_size": block[1]}))
            down = _add(b, launch(True, Call(
                definition=F.MoeExpertFp8GemmW, statics={**fp8, "K": e.width, "N": h},
                inputs={"xq": q2["x_q"], "sx": q2["x_s"], "e": ids, "g": weights,
                        "w": p("b_ptr", EXPERTS + "w2_weight"), "ws": p("b_scale_ptr", EXPERTS + "w2_weight_scale_inv")},
                outputs={"out": o("c_ptr", "down")}, rows=None), grid2))
        else:
            down = _add(b, launch(True, Call(
                definition=M.MoeExpertGemmWV2, statics={"E": e.experts, "K": e.width, "N": h, "DOT": self.dot},
                inputs={"x": mid["out"], "e": ids, "g": weights, "w": p("b_ptr", EXPERTS + "w2_weight")},
                outputs={"out": o("c_ptr", "down")}, rows=None), grid2))
        _add(b, _launch("_moe_C.moe_sum.default", Entry.DISPATCHER, ("output",), M.MoeSum, {"TOPK": e.topk, "H": h},
                        {"y": down["out"]}, {"out": o("output", "y")}, every))
        return b.done()

    @staticmethod
    def _tile(e: MoE, m: int, c: Configuration, block: tuple[int, int] | None,
              tiles: Mapping[tuple[str, int, int], Mapping[int, Tile]], where: str) -> Tile:
        """The launch configuration `try_get_optimal_moe_config` picks: the default under batch invariance, else the
        tuned table for the card and shape. Refused where the backend, a tuned table or the tensor-descriptor path is
        not stated or not lifted."""
        backend = c.engine.get("moe_backend")
        if backend != "triton" and not (c.mode is Mode.BATCH_INVARIANT and backend is None):
            raise Refused("no-kernel", f"{where}: the engine's moe_backend is {backend!r}, not 'triton', and outside "
                                       "batch invariance vLLM's backend choice is not decided here")
        for name in ("VLLM_TUNED_CONFIG_FOLDER", "VLLM_MOE_ROUTING_SIMULATION_STRATEGY"):
            if name in c.environment:
                raise Refused("no-kernel", f"{where}: {name} is set to {c.environment[name]!r}; expected unset")
        if c.environment.get("VLLM_TRITON_USE_TD", "0") != "0":
            raise Refused("no-kernel", f"{where}: VLLM_TRITON_USE_TD={c.environment['VLLM_TRITON_USE_TD']!r} "
                                       "selects the tensor-descriptor path, which is not lifted; expected unset or 0")
        if c.mode is Mode.BATCH_INVARIANT:
            if block is not None:
                raise Refused("no-kernel", f"{where}: block-FP8 experts under batch invariance")
            return INVARIANT_TILE
        if block is None:
            raise Refused("no-kernel", f"{where}: the default tiles of bf16 experts are not lifted")
        if block != (GROUP, GROUP):
            raise Refused("no-kernel", f"{where}: experts scaled in blocks of {block}; expected ({GROUP}, {GROUP})")
        table = next((t for d in c.card.drivers if (t := tiles.get((d, e.experts, e.width))) is not None),
                     None)
        if table is None:
            raise Refused("no-kernel", f"{where}: no tuned table lifted for {c.card.sku} at E={e.experts}, "
                                       f"N={e.width}, fp8_w8a8 block [{GROUP}, {GROUP}]")
        return table[min(table, key=lambda key: (abs(key - m), key))]

    @staticmethod
    def _e8m0(c: Configuration) -> bool:
        """`is_deep_gemm_e8m0_used`: both variables stated, and the DeepGEMM library among the build's."""
        stated = {n: c.environment.get(n) for n in ("VLLM_USE_DEEP_GEMM", "VLLM_USE_DEEP_GEMM_E8M0")}
        if any(v not in ("0", "1") for v in stated.values()):
            raise Refused("no-kernel", f"block-FP8 Triton experts: {stated} where each must be stated 0 or 1")
        return all(v == "1" for v in stated.values()) and "deep_gemm" in c.build.libraries

    @staticmethod
    def _select(e: MoE, shape: Shape, c: Configuration, where: str) -> Launch:
        """The routing launch: each token's top-k experts and their weights."""
        m = shape.launch_tokens
        logits = o("scores" if e.router == "sigmoid_bias" else "gating_output", "router")
        if e.router == "sigmoid_bias":
            if c.environment.get("VLLM_USE_FUSED_MOE_GROUPED_TOPK") != "1":
                raise Refused("no-kernel", f"{where}: VLLM_USE_FUSED_MOE_GROUPED_TOPK is "
                                           f"{c.environment.get('VLLM_USE_FUSED_MOE_GROUPED_TOPK')!r}; expected '1'")
            kernel = M.router_kernel(e.experts, m, e.topk)
            if kernel is None or not e.renormalize:
                raise Refused("no-kernel", f"{where}: grouped_topk over {e.experts} experts, top {e.topk}, "
                                           f"renormalize {e.renormalize} has no Definition")
            return _launch("_moe_C.grouped_topk.default", Entry.DISPATCHER, (), M.MoeRouterSigmoidBias,
                           {"E": e.experts, "TOPK": e.topk, "SCALE": e.scale, "KERNEL": kernel},
                           {"logits": logits, "bias": p("bias", "gate.e_score_correction_bias")},
                           {"weights": o("return.0", "w"), "ids": o("return.1", "ids")}, range(m),
                           constants={"n_group": 1, "renormalize": True, "routed_scaling_factor": repr(e.scale),
                                      "scoring_func": 1, "topk": e.topk, "topk_group": 1})
        if e.experts & (e.experts - 1) or e.experts > 512:
            raise Refused("no-kernel", f"{where}: topk_softmax over {e.experts} experts; expected a power of two "
                                       "up to 512")
        if m > tokens(shape):
            raise Refused("no-kernel", f"{where}: {m - tokens(shape)} padding rows, which topk_softmax routes by its "
                                       "is_padding mask; expected none")
        definition = M.MoeRouterTopKOrderedNorm if e.renormalize else M.MoeRouterTopKOrdered
        return _launch("_moe_C.topk_softmax.default", Entry.DISPATCHER,
                       ("topk_weights", "topk_indices", "token_expert_indices"), definition,
                       {"E": e.experts, "TOPK": e.topk, "VPT": _softmax_vpt(e.experts)}, {"logits": logits},
                       {"weights": o("topk_weights", "w"), "ids": o("topk_indices", "ids")}, range(m),
                       constants={"renormalize": e.renormalize})


@dataclass(frozen=True, kw_only=True)
class RoutedExperts:
    """FlashInfer's TRT-LLM block-FP8 MoE: the input's UE8M0 group quantization, then one launch that routes each token
    (DeepSeek-V3 routing over the gate's logits and bias), runs its experts and weights their sum. The routing and
    tiling inside the one launch are its own: no order they decide reaches a port."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        e, h, every = moe(model, shape), model.hidden, range(shape.launch_tokens)
        if e.router != "sigmoid_bias":
            raise Refused("no-kernel", f"layer {shape.layer}: TRT-LLM's DeepSeek-V3 routing over a {e.router} router")
        b = Builder()
        q = b.add((_launch("_C.per_token_group_fp8_quant.default", Entry.DISPATCHER, ("output_q", "output_s"),
                           deepgemm.Fp8GroupQuantUe8m0, {"K": h, "G": GROUP}, {"x": o("input", "x")},
                           {"x_q": o("output_q", "x_q"), "x_s": o("output_s", "x_s")}, every),))
        b.add((_launch("flashinfer.fused_moe.trtllm_fp8_block_scale_moe", Entry.PYTHON, (), MoeFfnTrtllm,
                       {"E": e.experts, "TOPK": e.topk, "SCALE": e.scale, "H": h, "I": e.width},
                       {"logits": o("routing_logits", "router"), "bias": p("routing_bias", "gate.e_score_correction_bias"),
                        "x": o("hidden_states", "x_q"), "sx": o("hidden_states_scale", "x_s"),
                        "w13": p("gemm1_weights", EXPERTS + "w13_weight"),
                        "s13": p("gemm1_weights_scale", EXPERTS + "w13_weight_scale_inv"),
                        "w2": p("gemm2_weights", EXPERTS + "w2_weight"),
                        "s2": p("gemm2_weights_scale", EXPERTS + "w2_weight_scale_inv")}, {"out": o("result", "y")},
                       every),), {"x": q["x_q"], "sx": q["x_s"]})
        return b.done()


@dataclass(frozen=True, kw_only=True)
class SharedExperts:
    """The shared experts' gated MLP: the gate and up projection, the activation, the down projection. Refused where
    they could run on a stream of their own (``SHARED_STREAM_PIN`` not set)."""

    linear: Kernel
    activation: Kernel

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        ffn = moe(model, shape)
        if configuration.environment.get(SHARED_STREAM_PIN) != "1":
            raise Refused("no-kernel", f"layer {shape.layer}: shared experts on their own stream ({SHARED_STREAM_PIN} unset)")
        width, h, c = ffn.width * ffn.shared, model.hidden, configuration
        b = Builder()
        up = b.add(relabel(self.linear.launches(replace(shape, features=(h, 2 * width)), model, c), "gate_up_proj.",
                           {"y": "gu"}))
        act_ = b.add(relabel(self.activation.launches(replace(shape, features=(2 * width, width)), model, c), "",
                             {"x": "gu", "y": "m"}), {"gu": up["out"]})
        b.add(relabel(self.linear.launches(replace(shape, features=(width, h)), model, c), "down_proj.", {"x": "m"}),
              {"x": act_["out"]})
        return b.done()
