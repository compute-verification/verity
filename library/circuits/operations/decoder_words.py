"""A decoder-only transformer's greedy serving on words, under vLLM's eager batch-invariant kernels: the layer's two halves
around attention, the final norm with the LM head, and the request's prefill and decode steps.

    LayerPre_v1{C, L0}        (h, res, layer weights, cos/sin row) -> (residual, q: NH x D, k: KVH x D, v: KVH x D): the input
                              norm (layer 0: `RMSNormTriton_v1` of h; else `RMSNormFusedCuda_v2` of h and res), the QKV matmul
                              and its bias, RoPE on q and k
    LayerPost_v1{C}           (attention's output, res, layer weights) -> (the MLP's output, residual): the output projection,
                              the fused norm, gate and up, SiLU and multiply, down
    Final_v1{C}               (h, res, the norm's weight, the LM head) -> token
    Serve_v1{C, LP, STEPS}    (prompt: LP tokens, weights) -> STEPS + 1 tokens, the first from the last prompt position

``C`` is the model's configuration, a dict of its dimensions (`B0_CONFIG`). The key-value cache grows a position a step, so
the decode steps are a chain of Calls, each at its own key count.
"""
from __future__ import annotations

from verity.circuits.defs import bind
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, RecordType, Tuple

from operations.activation.gated_words import SiluMulV1
from operations.attention.flash_words import Attention
from operations.embedding_words import Embedding
from operations.linear.matmul_words import BiasAdd, Gemm
from operations.math.words import BF16, I32
from operations.norm.rmsnorm_words import RMSNormFusedCuda, RMSNormTriton
from operations.position.rope_words import RoPE
from operations.sample.argmax_words import TokenSelect
from operations.unregistered import composite

__all__ = ["B0_CONFIG", "B1_CONFIG", "SMOL360_CONFIG", "Final", "LayerPost", "LayerPre", "Serve", "kv_type",
           "layer_weights_type", "weights_type"]

_VLLM = {"linear": "vllm batch_invariant matmul_kernel_persistent (Triton), no bias",
         "rmsnorm": "layers.0.input_layernorm: batch_invariant Triton _rms_norm_kernel; the other norms: CUDA _C.fused_add_rms_norm",
         "rope": "vllm _C.rotary_embedding (NeoX), bf16 cos/sin cache",
         "act": "vllm _C.silu_and_mul", "sampler": "greedy argmax over bf16 logits"}
_HEAD_DIM_64 = {"attention": "FA2 flash_fwd_splitkv_kernel, head dim 64 (block trait not established)", **_VLLM}

#: Qwen2.5-1.5B
B1_CONFIG = {
    "model": "Qwen/Qwen2.5-1.5B",
    "revision": "8faed761d45a263340a0528343f099c05c9a4323",
    "H": 1536, "NL": 28, "NH": 12, "KVH": 2, "D": 128, "I": 8960, "V": 151936,
    "QKV": 2048, "GU": 17920, "EPS": 1e-6, "ROPE_THETA": 1_000_000.0, "MAX_POS": 131072, "BIAS": True,
    "tie_word_embeddings": True,
    "profile": {"attention": "FA2 flash_fwd_splitkv_kernel<128,64,64,4> num_splits=1, causal, --use_fast_math",
                "linear": "vllm batch_invariant matmul_kernel_persistent (Triton), bias as a separate aten.add",
                "rmsnorm": "layers.0.input_layernorm: batch_invariant Triton _rms_norm_kernel; the other 55 norms: CUDA _C.fused_add_rms_norm",
                "rope": _VLLM["rope"], "act": _VLLM["act"], "sampler": _VLLM["sampler"]},
}
#: SmolLM2-135M: no QKV bias, head dim 64
B0_CONFIG = {
    "model": "HuggingFaceTB/SmolLM2-135M",
    "revision": None,
    "H": 576, "NL": 30, "NH": 9, "KVH": 3, "D": 64, "I": 1536, "V": 49152,
    "QKV": 960, "GU": 3072, "EPS": 1e-5, "ROPE_THETA": 100_000.0, "MAX_POS": 8192, "BIAS": False,
    "tie_word_embeddings": True,
    "profile": _HEAD_DIM_64,
}
#: SmolLM2-360M: B0's architecture at other widths
SMOL360_CONFIG = {
    "model": "HuggingFaceTB/SmolLM2-360M",
    "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
    "H": 960, "NL": 32, "NH": 15, "KVH": 5, "D": 64, "I": 2560, "V": 49152,
    "QKV": 1600, "GU": 5120, "EPS": 1e-5, "ROPE_THETA": 100_000.0, "MAX_POS": 8192, "BIAS": False,
    "tie_word_embeddings": True,
    "profile": _HEAD_DIM_64,
}


def layer_weights_type(C: dict) -> RecordType:
    H = C["H"]
    return RecordType(("ln1", Array(H, BF16)), ("qkv_w", Array(C["QKV"], Array(H, BF16))),
                      *([("qkv_b", Array(C["QKV"], BF16))] if C.get("BIAS", True) else []),
                      ("o_w", Array(H, Array(C["NH"] * C["D"], BF16))), ("ln2", Array(H, BF16)),
                      ("gate_up_w", Array(C["GU"], Array(H, BF16))), ("down_w", Array(H, Array(C["I"], BF16))))


def weights_type(C: dict) -> RecordType:
    """An untied LM head is one more table after the base fields."""
    table = Array(C["V"], Array(C["H"], BF16))
    return RecordType(("embed", table), ("layers", Array(C["NL"], layer_weights_type(C))), ("norm", Array(C["H"], BF16)),
                      ("cos_sin", Array(C["MAX_POS"], Array(C["D"], BF16))),
                      *([] if C.get("tie_word_embeddings", True) else [("lm_head", table)]))


def kv_type(C: dict, T: int) -> Array:
    return Array(T, Array(C["KVH"], Array(C["D"], BF16)))


def _row(C: dict) -> Array:
    return Array(C["H"], BF16)


def _heads(C: dict, heads: str) -> Array:
    return Array(C[heads], Array(C["D"], BF16))


@composite("LayerPre", 1, ["C", "L0"],
           lambda S: ((("h", _row(S.C)), ("res", _row(S.C)), ("w", layer_weights_type(S.C)), ("cs", Array(S.C["D"], BF16))),
                      Tuple(_row(S.C), _heads(S.C, "NH"), _heads(S.C, "KVH"), _heads(S.C, "KVH"))),
           conformance="exact-model-tested")
def LayerPre(B, S, h, res, w, cs):
    C = S.C
    H, NH, KVH, D = C["H"], C["NH"], C["KVH"], C["D"]
    if S.L0:
        x, n1 = h, B.call(bind(RMSNormTriton, N=H, EPS=C["EPS"]), h, w["ln1"])
    else:
        normed = B.call(bind(RMSNormFusedCuda, N=H, EPS=C["EPS"]), h, res, w["ln1"])
        n1, x = normed[0], normed[1]
    qkv = B.call(bind(Gemm, K=H, N=C["QKV"]), n1, w["qkv_w"])
    if C.get("BIAS", True):
        qkv = B.call(bind(BiasAdd, N=C["QKV"]), qkv, w["qkv_b"])
    q = Coll(_heads(C, "NH"), qkv.refs.slice(0, NH * D))
    k = Coll(_heads(C, "KVH"), qkv.refs.slice(NH * D, (NH + KVH) * D))
    v = Coll(_heads(C, "KVH"), qkv.refs.slice((NH + KVH) * D, (NH + 2 * KVH) * D))
    return tuple_of(x, B.call(bind(RoPE, NHEADS=NH, D=D), q, cs), B.call(bind(RoPE, NHEADS=KVH, D=D), k, cs), v)


@composite("LayerPost", 1, ["C"],
           lambda S: ((("attn", _heads(S.C, "NH")), ("res", _row(S.C)), ("w", layer_weights_type(S.C))),
                      Tuple(_row(S.C), _row(S.C))),
           conformance="exact-model-tested")
def LayerPost(B, S, attn, res, w):
    C = S.C
    H, heads = C["H"], C["NH"] * C["D"]
    o = B.call(bind(Gemm, K=heads, N=H), Coll(Array(heads, BF16), attn.refs), w["o_w"])
    normed = B.call(bind(RMSNormFusedCuda, N=H, EPS=C["EPS"]), o, res, w["ln2"])
    gate_up = B.call(bind(Gemm, K=H, N=C["GU"]), normed[0], w["gate_up_w"])
    down = B.call(bind(Gemm, K=C["I"], N=H), B.call(bind(SiluMulV1, I=C["I"]), gate_up), w["down_w"])
    return tuple_of(down, normed[1])


@composite("Final", 1, ["C"],
           lambda S: ((("h", _row(S.C)), ("res", _row(S.C)), ("norm_w", _row(S.C)), ("lm_head", Array(S.C["V"], _row(S.C)))), I32),
           conformance="model-untested")
def Final(B, S, h, res, norm_w, lm_head):
    C = S.C
    normed = B.call(bind(RMSNormFusedCuda, N=C["H"], EPS=C["EPS"]), h, res, norm_w)[0]
    return B.call(bind(TokenSelect, V=C["V"]), B.call(bind(Gemm, K=C["H"], N=C["V"]), normed, lm_head))


def _positions(B, C: dict, tokens: Coll, weights: Coll, first: int, count: int, caches):
    """Every layer at positions first .. first + count - 1: in a prefill (``caches`` None) each attends to the positions before
    it in the call, in a decode step the one position to ``caches`` and itself. Returns each layer's new (key, value) rows
    and each position's final (h, res)."""
    hs = [B.call(bind(Embedding, V=C["V"], H=C["H"]), tokens[i], weights["embed"], name=f"t={first + i}/embed")
          for i in range(count)]
    res = [None] * count
    rows = []
    for layer in range(C["NL"]):
        w = weights["layers"][layer]
        pre = [B.call(bind(LayerPre, C=C, L0=layer == 0), hs[i], hs[i] if layer == 0 else res[i], w,
                      weights["cos_sin"][first + i], name=f"t={first + i}/layers.{layer}/pre") for i in range(count)]
        keys = Coll(kv_type(C, count), concat([p[2].refs for p in pre]))
        values = Coll(kv_type(C, count), concat([p[3].refs for p in pre]))
        rows.append((keys, values))
        if caches is not None:
            keys = Coll(kv_type(C, first + count), concat([caches[layer][0].refs, keys.refs]))
            values = Coll(kv_type(C, first + count), concat([caches[layer][1].refs, values.refs]))
        for i in range(count):
            T = first + i + 1
            attention = B.call(bind(Attention, T=T, NH=C["NH"], KVH=C["KVH"], D=C["D"]), pre[i][1], keys[0:T], values[0:T],
                               name=f"t={T - 1}/layers.{layer}/attn")
            post = B.call(bind(LayerPost, C=C), attention, pre[i][0], w, name=f"t={T - 1}/layers.{layer}/post")
            hs[i], res[i] = post[0], post[1]
    return rows, list(zip(hs, res))


@composite("Serve", 1, ["C", "LP", "STEPS"],
           lambda S: ((("prompt", Array(S.LP, I32)), ("weights", weights_type(S.C))), Array(S.STEPS + 1, I32)),
           conformance="model-untested")
def Serve(B, S, prompt, weights):
    C, LP = S.C, S.LP

    def final(state, position: int) -> Coll:
        return B.call(bind(Final, C=C), state[0], state[1], weights["norm"], weights["embed"], name=f"t={position}/final")

    caches, states = _positions(B, C, prompt, weights, 0, LP, None)
    tokens = [final(states[-1], LP - 1)]
    for position in range(LP, LP + S.STEPS):
        rows, states = _positions(B, C, Coll(Array(1, I32), tokens[-1].refs), weights, position, 1, caches)
        caches = [(Coll(kv_type(C, position + 1), concat([cache[0].refs, new[0].refs])),
                   Coll(kv_type(C, position + 1), concat([cache[1].refs, new[1].refs]))) for cache, new in zip(caches, rows)]
        tokens.append(final(states[0], position))
    return Coll(Array(S.STEPS + 1, I32), concat([t.refs for t in tokens]))
