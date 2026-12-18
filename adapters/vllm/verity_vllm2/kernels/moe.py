"""The mixture-of-experts kernels: the router, the routed experts and the shared experts."""

from __future__ import annotations

from dataclasses import dataclass, replace

from op_circuits.registry import bf16_gemm_check, cublas_bf16, deepgemm, ll_bf16
from op_circuits.registry.trtllm_moe_routed import MoeFfnTrtllm
from verity.circuits.defs import FunctionDefinition

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Model, MoE
from .kernel import Arg, Builder, Call, Entry, GridRule, Kernel, Launch, Shape, Signature, layer, relabel
from .single import cublas_route, o, p

GROUP = 128
"""The block-FP8 group of the routed experts' input quantization."""
SHARED_STREAM_PIN = "VLLM_DISABLE_SHARED_EXPERTS_STREAM"
"""The environment variable that keeps the shared experts on the main stream, so their order against the routed
experts is vLLM's, not the hardware's."""
LL_BF16_GEMM = "vllm.model_executor.layers.fused_moe.router.gate_linear.ll_bf16_gemm"


def _launch(symbol: str, entry: Entry, writes: tuple[str, ...], definition: FunctionDefinition, statics: dict[str, object],
            inputs: dict[str, Arg], outputs: dict[str, Arg], rows: range) -> Launch:
    return Launch(signature=Signature(symbol=symbol, entry=entry, constants={}, warps=None, grid=GridRule.TOKENS,
                                      writes=writes, scratch=(), hardware_order=None),
                  calls=(Call(definition=definition, statics=statics, inputs=inputs, outputs=outputs, rows=rows),))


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
        every, ll = range(m), {"x": o("x", "x"), "w": p("weight", "weight")}
        if kind == "dotprod":
            return (_launch(LL_BF16_GEMM, Entry.PYTHON, ("output",), ll_bf16.LlBf16DotprodGemmWord,
                            {"N": n, "K": k, **statics, "FMA": bf16_gemm_check.DEFAULT_LL_BF16_FMA}, ll,
                            {"out": o("output", "y")}, every),)
        if kind == "splitk":
            return (_launch(LL_BF16_GEMM, Entry.PYTHON, ("output",), ll_bf16.LlBf16SplitKGemmWord,
                            {"N": n, "K": k, **statics, "DOT": self.dot}, ll, {"out": o("output", "y")}, every),)
        route, split = cublas_route("router", shape, configuration, k, n)
        mm = {"x": o("self", "x"), "w": p("mat2", "weight")}
        if route == "splitk":
            return (_launch("aten.mm.dtype", Entry.DISPATCHER, (), cublas_bf16.CublasSplitKGemmF32OutWord,
                            {"K": k, "N": n, "SPLIT_K": split["SPLIT_K"], "DOT": self.dot}, mm, {"out": o("result", "y")},
                            every),)
        return (_launch("aten.mm.dtype", Entry.DISPATCHER, (), cublas_bf16.GemmF32OutWord, {"K": k, "N": n, "DOT": self.dot},
                        mm, {"out": o("result", "y")}, every),)


@dataclass(frozen=True, kw_only=True)
class RoutedExperts:
    """FlashInfer's TRT-LLM block-FP8 MoE: the input's UE8M0 group quantization, then one launch that routes each token
    (DeepSeek-V3 routing over the gate's logits and bias), runs its experts and weights their sum. The routing and
    tiling inside the one launch are its own: no order they decide reaches a port."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        e, h, every = moe(model, shape), model.hidden, range(shape.launch_tokens)
        if e.router != "sigmoid_bias":
            raise Refused("no-kernel", f"layer {shape.layer}: TRT-LLM's DeepSeek-V3 routing over a {e.router} router")
        experts = "experts.routed_experts."
        b = Builder()
        q = b.add((_launch("_C.per_token_group_fp8_quant.default", Entry.DISPATCHER, ("output_q", "output_s"),
                           deepgemm.Fp8GroupQuantUe8m0, {"K": h, "G": GROUP}, {"x": o("input", "x")},
                           {"x_q": o("output_q", "x_q"), "x_s": o("output_s", "x_s")}, every),))
        b.add((_launch("flashinfer.fused_moe.trtllm_fp8_block_scale_moe", Entry.PYTHON, (), MoeFfnTrtllm,
                       {"E": e.experts, "TOPK": e.topk, "SCALE": e.scale, "H": h, "I": e.width},
                       {"logits": o("routing_logits", "router"), "bias": p("routing_bias", "gate.e_score_correction_bias"),
                        "x": o("hidden_states", "x_q"), "sx": o("hidden_states_scale", "x_s"),
                        "w13": p("gemm1_weights", experts + "w13_weight"),
                        "s13": p("gemm1_weights_scale", experts + "w13_weight_scale_inv"),
                        "w2": p("gemm2_weights", experts + "w2_weight"),
                        "s2": p("gemm2_weights_scale", experts + "w2_weight_scale_inv")}, {"out": o("result", "y")},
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
        act = b.add(relabel(self.activation.launches(replace(shape, features=(2 * width, width)), model, c), "",
                            {"x": "gu", "y": "m"}), {"gu": up["out"]})
        b.add(relabel(self.linear.launches(replace(shape, features=(width, h)), model, c), "down_proj.", {"x": "m"}),
              {"x": act["out"]})
        return b.done()
