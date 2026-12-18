"""The mixture-of-experts kernels: the router, the routed experts and the shared experts."""

from __future__ import annotations

from dataclasses import dataclass, replace

from op_circuits.registry import b1, bf16_gemm_check, cublas_bf16, deepgemm, ll_bf16
from op_circuits.registry.trtllm_moe_routed import MoeFfnTrtllm
from verity.circuits.defs import FunctionDefinition

from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import MLP, Model, MoE
from .kernel import Arg, Builder, Call, Entry, GridRule, Kernel, Launch, Rows, Shape, Signature, ViewRule, layer
from .single import cublas_route

GROUP = 128
"""The block-FP8 group of the routed experts' input quantization."""
SHARED_STREAM_PIN = "VLLM_DISABLE_SHARED_EXPERTS_STREAM"
"""The environment variable that keeps the shared experts on the main stream, so they launch before the routed ones."""

LL_BF16_GEMM = "vllm.model_executor.layers.fused_moe.router.gate_linear.ll_bf16_gemm"

TOKEN, SHARED = Rows.PER_TOKEN, Rows.SHARED
ROW, FLAT = ViewRule.ROW_MAJOR, ViewRule.CONTIGUOUS


def _a(argument: str, rows: Rows = TOKEN, view: ViewRule = ROW) -> Arg:
    return Arg(argument=argument, rows=rows, view=view)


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
        every, ll = range(m), {"x": _a("x"), "w": _a("weight", SHARED, FLAT)}
        if kind == "dotprod":
            return (_launch(LL_BF16_GEMM, Entry.PYTHON, ("output",), ll_bf16.LlBf16DotprodGemmWord,
                            {"N": n, "K": k, **statics, "FMA": bf16_gemm_check.DEFAULT_LL_BF16_FMA}, ll, {"out": _a("output")},
                            every),)
        if kind == "splitk":
            return (_launch(LL_BF16_GEMM, Entry.PYTHON, ("output",), ll_bf16.LlBf16SplitKGemmWord,
                            {"N": n, "K": k, **statics, "DOT": self.dot}, ll, {"out": _a("output")}, every),)
        route, split = cublas_route("router", shape, configuration, k, n)
        mm = {"x": _a("self"), "w": _a("mat2", SHARED, FLAT)}
        if route == "splitk":
            return (_launch("aten.mm.dtype", Entry.DISPATCHER, (), cublas_bf16.CublasSplitKGemmF32OutWord,
                            {"K": k, "N": n, "SPLIT_K": split["SPLIT_K"], "DOT": self.dot}, mm, {"out": _a("result")}, every),)
        return (_launch("aten.mm.dtype", Entry.DISPATCHER, (), cublas_bf16.GemmF32OutWord, {"K": k, "N": n, "DOT": self.dot},
                        mm, {"out": _a("result")}, every),)


@dataclass(frozen=True, kw_only=True)
class RoutedExperts:
    """FlashInfer's TRT-LLM block-FP8 MoE: the input's UE8M0 group quantization, then one launch that routes each token
    (DeepSeek-V3 routing over the gate's logits and bias), runs its experts and weights their sum; then the shared
    experts' output (input ``shared``) added. The routing and tiling inside the one launch are its own: no order they
    decide reaches a port."""

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        e, h, every = moe(model, shape), model.hidden, range(shape.launch_tokens)
        if e.router != "sigmoid_bias":
            raise Refused("no-kernel", f"layer {shape.layer}: TRT-LLM's DeepSeek-V3 routing over a {e.router} router")
        b = Builder()
        q = b.add((_launch("_C.per_token_group_fp8_quant.default", Entry.DISPATCHER, ("output_q", "output_s"), deepgemm.Fp8GroupQuantUe8m0,
                           {"K": h, "G": GROUP}, {"x": _a("input")}, {"x_q": _a("output_q"), "x_s": _a("output_s")}, every),))
        routed = b.add((_launch("flashinfer.fused_moe.trtllm_fp8_block_scale_moe", Entry.PYTHON, (), MoeFfnTrtllm,
                                {"E": e.experts, "TOPK": e.topk, "SCALE": e.scale, "H": h, "I": e.width},
                                {"logits": _a("routing_logits"), "bias": _a("routing_bias", SHARED, FLAT), "x": _a("hidden_states"),
                                 "sx": _a("hidden_states_scale"), "w13": _a("gemm1_weights", SHARED, FLAT),
                                 "s13": _a("gemm1_weights_scale", SHARED, FLAT), "w2": _a("gemm2_weights", SHARED, FLAT),
                                 "s2": _a("gemm2_weights_scale", SHARED, FLAT)}, {"out": _a("result")}, every),),
                       {"x": q["x_q"], "sx": q["x_s"]})
        b.add((_launch("aten.add.Tensor", Entry.DISPATCHER, (), b1.ResidualAdd, {"N": h}, {"x": _a("self"), "r": _a("other")},
                       {"out": _a("result")}, every),), {"r": routed["out"]})
        return b.done()


@dataclass(frozen=True, kw_only=True)
class SharedExperts:
    """A gated MLP: the gate and up projection, the activation, the down projection, at the width of the layer's shared
    experts, or of its MLP where it has no routed experts. Refused where the shared experts could run on a stream of
    their own (``SHARED_STREAM_PIN`` not set), which leaves their order against the routed experts to the hardware."""

    linear: Kernel
    activation: Kernel

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        ffn = layer(model, shape).ffn
        if isinstance(ffn, MoE):
            if configuration.environment.get(SHARED_STREAM_PIN) != "1":
                raise Refused("no-kernel", f"layer {shape.layer}: shared experts on their own stream ({SHARED_STREAM_PIN} unset)")
            width = ffn.width * ffn.shared
        else:
            assert isinstance(ffn, MLP)
            width = ffn.width
        if width == 0:
            return ()
        b, h = Builder(), model.hidden
        up = b.add(self.linear.launches(replace(shape, features=(h, 2 * width)), model, configuration))
        act = b.add(self.activation.launches(replace(shape, features=(2 * width, width)), model, configuration), {"gu": up["out"]})
        b.add(self.linear.launches(replace(shape, features=(width, h)), model, configuration), {"x": act["out"]})
        return b.done()
