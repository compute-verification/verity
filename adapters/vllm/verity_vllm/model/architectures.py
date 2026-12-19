"""Data: what each vLLM model class reads from config.json and runs, each key with the vLLM source it comes from."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

Scalar = int | float | str | bool


@dataclass(frozen=True, kw_only=True)
class Derived:
    """A key vLLM computes where config.json omits it, by ``rule``."""

    rule: str


@dataclass(frozen=True, kw_only=True)
class ConfigKey:
    """Where `describe` reads one of its fields: the first of ``keys`` config.json states (``a.b`` is ``b`` inside
    ``a``; null counts as absent), else ``fallback``, the value vLLM's class takes; None where vLLM requires the key,
    and ``keys`` empty where vLLM fixes the value. ``source`` is the vLLM path and line at the configuration's build."""

    keys: tuple[str, ...]
    fallback: Scalar | Derived | None
    source: str


@dataclass(frozen=True, kw_only=True)
class Architecture:
    """A model type as its vLLM class runs it. ``keys`` by `describe`'s field; ``requires`` the only values of a
    config.json key the class is described at (None: absent); ``parameters`` each region's vLLM parameter name by
    role, ``{layer}`` its decoder layer, ``layer`` and ``draft`` the prefixes of a layer's and the draft layer's
    roles; ``unquantized`` the modules vLLM builds unquantized, which an FP8 checkpoint must list as not converted;
    ``unbuilt`` checkpoint modules vLLM builds nothing for, which modules_to_not_convert may list to no effect;
    ``attention`` and ``ffn`` the block kinds (`Extensions.blocks`) of which each layer has one in that place."""

    model_type: str
    vllm_class: str
    attention: tuple[str, ...]
    ffn: tuple[str, ...]
    norm: Literal["rms", "rms_plus_one", "layer"]
    norms: Literal[2, 4]
    qk_norm: Literal["none", "head", "all"]
    router: Literal["softmax", "sigmoid_bias"] | None
    window: Literal["none", "all", "even"]
    gated: bool
    rope_interleaved: bool
    embed_scale: bool
    keys: Mapping[str, ConfigKey]
    requires: Mapping[str, tuple[object, ...]]
    parameters: Mapping[str, str]
    unquantized: tuple[str, ...]
    unbuilt: tuple[str, ...]


VOCAB_PADDING = 64
"""vocab_parallel_embedding.py DEFAULT_VOCAB_PADDING_SIZE: the embedding and LM head rows are the vocabulary padded to
a multiple of this, then split among the ranks."""

LLAMA3_ROPE = "llama3"
"""rotary_embedding/llama3_rope.py Llama3RotaryEmbedding: the rope_type `describe` reads as `Llama3Scaling`."""

_LLAMA = "vllm/model_executor/models/llama.py"
_QWEN2 = "vllm/model_executor/models/qwen2.py"
_QWEN3 = "vllm/model_executor/models/qwen3.py"
_GEMMA2 = "vllm/model_executor/models/gemma2.py"
_NEOX = "vllm/model_executor/models/gpt_neox.py"
_OLMOE = "vllm/model_executor/models/olmoe.py"
_Q3MOE = "vllm/model_executor/models/qwen3_moe.py"
_DSV2 = "vllm/model_executor/models/deepseek_v2.py"
_DSA = "vllm/models/deepseek_v32/nvidia/model.py"
_DSA_ATTN = "vllm/models/deepseek_v32/attention.py"
_CFG = "vllm/transformers_utils/config.py (transformers PretrainedConfig)"


def _k(*keys: str, fallback: Scalar | Derived | None = None, source: str) -> ConfigKey:
    return ConfigKey(keys=keys, fallback=fallback, source=source)


def _fixed(value: Scalar, source: str) -> ConfigKey:
    return ConfigKey(keys=(), fallback=value, source=source)


_BASE: dict[str, ConfigKey] = {
    "hidden": _k("hidden_size", source=f"{_LLAMA} LlamaModel: config.hidden_size"),
    "layers": _k("num_hidden_layers", source=f"{_LLAMA} LlamaModel: make_layers(config.num_hidden_layers)"),
    "heads": _k("num_attention_heads", source=f"{_LLAMA} LlamaAttention: num_heads"),
    "kv_heads": _k("num_key_value_heads", "num_attention_heads",
                   source=f"{_LLAMA} LlamaDecoderLayer: getattr(config, 'num_key_value_heads', num_attention_heads)"),
    "head_dim": _k("head_dim", fallback=Derived(rule="hidden_size // num_attention_heads"),
                   source=f"{_LLAMA} LlamaAttention: getattr(config, 'head_dim', hidden_size // num_heads)"),
    "width": _k("intermediate_size", source=f"{_LLAMA} LlamaMLP: intermediate_size"),
    "vocab": _k("vocab_size", source=f"{_LLAMA} VocabParallelEmbedding(config.vocab_size)"),
    "eps": _k("rms_norm_eps", source=f"{_LLAMA} RMSNorm(eps=config.rms_norm_eps)"),
    "theta": _k("rope_theta", "rope_parameters.rope_theta", fallback=10_000.0,
                source=f"{_LLAMA} get_rope(rope_parameters); transformers' default theta 1e4"),
    "positions": _k("max_position_embeddings", source=f"{_LLAMA} get_rope(max_position=max_position_embeddings)"),
    "tied": _k("tie_word_embeddings", fallback=False, source=f"{_LLAMA}:267-274 LlamaForCausalLM: lm_head tied when set"),
    "dtype": _k("dtype", "torch_dtype", source=f"{_CFG}: the checkpoint's dtype"),
    "qkv_bias": _k("attention_bias", fallback=False, source=f"{_LLAMA}:267-274 bias = getattr(config, 'attention_bias')"),
    "o_bias": _k("attention_bias", fallback=False, source=f"{_LLAMA}:267-274 o_proj bias = attention_bias"),
    "mlp_bias": _k("mlp_bias", fallback=False, source=f"{_LLAMA} LlamaMLP(bias=getattr(config, 'mlp_bias', False))"),
    "activation": _k("hidden_act", source=f"{_LLAMA} LlamaMLP: SiluAndMul, hidden_act must be silu"),
    "window": _k("sliding_window", fallback=0, source=f"{_CFG}: model-level sliding_window, FA2's window_size_left"),
    "rope_fraction": _fixed(1.0, f"{_LLAMA} get_rope(head_size): rotary over the whole head"),
    "attention_reduces": _fixed(True, f"{_LLAMA}:175-180 o_proj = RowParallelLinear(reduce_results=True) sums the ranks"),
    "mlp_reduces": _fixed(True, f"{_LLAMA}:91,103-108 LlamaMLP(reduce_results=True): down_proj sums the ranks"),
}

_LLAMA_PARAMETERS: dict[str, str] = {
    "embed": "model.embed_tokens.weight", "norm": "model.norm.weight", "lm_head": "lm_head.weight",
    "cos_sin": "model.layers.0.self_attn.rotary_emb.cos_sin_cache", "layer": "model.layers.{layer}.",
    "ln1": "input_layernorm.weight", "ln2": "post_attention_layernorm.weight",
    "qkv": "self_attn.qkv_proj.weight", "qkv_bias": "self_attn.qkv_proj.bias",
    "o": "self_attn.o_proj.weight", "o_bias": "self_attn.o_proj.bias",
    "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
    "gate_up": "mlp.gate_up_proj.weight", "gate_up_bias": "mlp.gate_up_proj.bias",
    "down": "mlp.down_proj.weight", "down_bias": "mlp.down_proj.bias",
}

_MOE_PARAMETERS: dict[str, str] = {
    **_LLAMA_PARAMETERS, "router": "mlp.gate.weight",
    "w13": "mlp.experts.routed_experts.w13_weight", "w2": "mlp.experts.routed_experts.w2_weight",
}

def _dense(model_type: str, vllm_class: str, keys: Mapping[str, ConfigKey], requires: Mapping[str, tuple[object, ...]], *,
           qk_norm: Literal["none", "head"], window: Literal["none", "all"]) -> Architecture:
    return Architecture(model_type=model_type, vllm_class=vllm_class, attention=("gqa",), ffn=("mlp",), norm="rms", norms=2,
                        qk_norm=qk_norm, router=None, window=window, gated=True, rope_interleaved=False,
                        embed_scale=False, keys={**_BASE, **keys}, requires={**_SILU, **requires},
                        parameters=_LLAMA_PARAMETERS, unquantized=(), unbuilt=())


_SILU: Mapping[str, tuple[object, ...]] = {"hidden_act": ("silu",)}

_GLM_LAYER = {
    "ln1": "input_layernorm.weight", "ln2": "post_attention_layernorm.weight",
    "qkv_a": "self_attn.fused_qkv_a_proj.weight", "q_a_norm": "self_attn.q_a_layernorm.weight",
    "q_b": "self_attn.q_b_proj.weight", "kv_a_norm": "self_attn.kv_a_layernorm.weight",
    "kv_b": "self_attn.kv_b_proj.weight", "w_uk_t": "self_attn.W_UK_T", "w_uv": "self_attn.W_UV",
    "o": "self_attn.o_proj.weight", "k_scale": "self_attn._k_scale",
    "q_scale": "self_attn._q_scale",
    "index_wq_b": "self_attn.indexer.wq_b.weight", "index_wk": "self_attn.indexer.wk_weights_proj.weight",
    "index_k_norm": "self_attn.indexer.k_norm.weight", "index_k_norm_bias": "self_attn.indexer.k_norm.bias",
    "gate_up": "mlp.gate_up_proj.weight", "down": "mlp.down_proj.weight",
    "router": "mlp.gate.weight", "router_bias": "mlp.gate.e_score_correction_bias",
    "shared_gate_up": "mlp.shared_experts.gate_up_proj.weight", "shared_down": "mlp.shared_experts.down_proj.weight",
    "w13": "mlp.experts.routed_experts.w13_weight", "w2": "mlp.experts.routed_experts.w2_weight",
}

ARCHITECTURES: Mapping[str, Architecture] = {
    "llama": _dense("llama", "LlamaForCausalLM", {}, {"attention_bias": (None, False)}, qk_norm="none", window="all"),
    "mistral": _dense("mistral", "MistralForCausalLM", {}, {"attention_bias": (None, False)}, qk_norm="none",
                      window="all"),
    "phi3": _dense("phi3", "Phi3ForCausalLM", {}, {"attention_bias": (None, False)}, qk_norm="none", window="all"),
    "qwen2": _dense("qwen2", "Qwen2ForCausalLM", {
        "theta": _k("rope_theta", "rope_parameters.rope_theta", fallback=1_000_000.0,
                    source=f"{_QWEN2}:247 set_default_rope_theta(config, 1000000)"),
        "qkv_bias": _fixed(True, f"{_QWEN2}:156-163 QKVParallelLinear(..., bias=True)"),
        "o_bias": _fixed(False, f"{_QWEN2}:156-163 o_proj bias=False"),
        "mlp_bias": _fixed(False, f"{_QWEN2} Qwen2MLP: bias=False"),
    }, {"use_sliding_window": (None, False)}, qk_norm="none", window="none"),
    "qwen3": _dense("qwen3", "Qwen3ForCausalLM", {
        "theta": _k("rope_theta", "rope_parameters.rope_theta", fallback=1_000_000.0,
                    source=f"{_QWEN3} set_default_rope_theta(config, 1000000)"),
        "qkv_bias": _k("attention_bias", fallback=False, source=f"{_QWEN3}:204 getattr(config, 'attention_bias', False)"),
        "o_bias": _fixed(False, f"{_QWEN3} o_proj bias=False"),
        "mlp_bias": _fixed(False, f"{_QWEN3} Qwen3MLP: bias=False"),
    }, {"use_sliding_window": (None, False)}, qk_norm="head", window="none"),
    "gemma2": Architecture(
        model_type="gemma2", vllm_class="Gemma2ForCausalLM", attention=("gqa",), ffn=("mlp",), norm="rms_plus_one", norms=4,
        qk_norm="none", router=None, window="even", gated=True, rope_interleaved=False, embed_scale=True,
        keys={**_BASE,
              "tied": _k("tie_word_embeddings", fallback=True,
                         source=f"{_GEMMA2}:364-368 logits from embed_tokens; transformers Gemma2Config default True"),
              "activation": _k("hidden_activation", "hidden_act",
                               source=f"{_GEMMA2}:81-86 Gemma2MLP: GeluAndMul(approximate='tanh')"),
              "o_bias": _k("attention_bias", fallback=False, source=f"{_GEMMA2}:136,143 bias=config.attention_bias"),
              "mlp_bias": _fixed(False, f"{_GEMMA2} Gemma2MLP: bias=False"),
              "softcap": _k("attn_logit_softcapping", fallback=0.0, source=f"{_GEMMA2}:202 attn_logits_soft_cap"),
              "final_softcap": _k("final_logit_softcapping", fallback=0.0, source=f"{_GEMMA2}:342-343 LogitsProcessor(soft_cap)"),
              "query_scalar": _k("query_pre_attn_scalar", source=f"{_GEMMA2}:129 scaling = query_pre_attn_scalar**-0.5")},
        requires={"hidden_activation": ("gelu_pytorch_tanh",)}, unquantized=(), unbuilt=(),
        parameters={**_LLAMA_PARAMETERS, "ln_pre_mlp": "pre_feedforward_layernorm.weight",
                    "ln_post_mlp": "post_feedforward_layernorm.weight", "normalizer": "model.normalizer"}),
    "gpt_neox": Architecture(
        model_type="gpt_neox", vllm_class="GPTNeoXForCausalLM", attention=("gqa",), ffn=("mlp",), norm="layer", norms=2,
        qk_norm="none", router=None, window="none", gated=False, rope_interleaved=False, embed_scale=False,
        keys={**_BASE,
              "eps": _k("layer_norm_eps", source=f"{_NEOX}:159-164 nn.LayerNorm(eps=layer_norm_eps)"),
              "theta": _k("rotary_emb_base", "rope_parameters.rope_theta", fallback=10_000.0,
                          source=f"{_NEOX}:92-96 get_rope(rope_parameters); transformers maps rotary_emb_base"),
              "rope_fraction": _k("rotary_pct", fallback=1.0, source=f"{_NEOX}:92-96 rotary_dim = int(head_size * rotary_pct)"),
              "qkv_bias": _k("attention_bias", fallback=True, source=f"{_NEOX}:70,80 getattr(config, 'attention_bias', True)"),
              "o_bias": _k("attention_bias", fallback=True, source=f"{_NEOX}:87 dense bias=self.bias"),
              "mlp_bias": _fixed(True, f"{_NEOX}:128-139 dense_h_to_4h, dense_4h_to_h bias=True"),
              "parallel": _k("use_parallel_residual", source=f"{_NEOX}:158,181-186 x + attn(ln1(x)) + mlp(ln2(x))")},
        requires={"sliding_window": (None,), "hidden_act": ("gelu",)}, unquantized=(), unbuilt=(),
        parameters={"embed": "gpt_neox.embed_in.weight", "norm": "gpt_neox.final_layer_norm.weight",
                    "norm_bias": "gpt_neox.final_layer_norm.bias", "lm_head": "embed_out.weight",
                    "cos_sin": "gpt_neox.layers.0.attention.rotary_emb.cos_sin_cache", "layer": "gpt_neox.layers.{layer}.",
                    "ln1": "input_layernorm.weight", "ln1_bias": "input_layernorm.bias",
                    "ln2": "post_attention_layernorm.weight", "ln2_bias": "post_attention_layernorm.bias",
                    "qkv": "attention.query_key_value.weight", "qkv_bias": "attention.query_key_value.bias",
                    "o": "attention.dense.weight", "o_bias": "attention.dense.bias",
                    "up": "mlp.dense_h_to_4h.weight", "up_bias": "mlp.dense_h_to_4h.bias",
                    "down": "mlp.dense_4h_to_h.weight", "down_bias": "mlp.dense_4h_to_h.bias"}),
    "olmoe": Architecture(
        model_type="olmoe", vllm_class="OlmoeForCausalLM", attention=("gqa",), ffn=("moe",), norm="rms", norms=2,
        qk_norm="all", router="softmax", window="none", gated=True, rope_interleaved=False, embed_scale=False,
        keys={**_BASE,
              "eps": _fixed(1e-5, f"{_OLMOE}:239-240,292 RMSNorm(hidden_size, eps=1e-5)"),
              "qkv_bias": _fixed(False, f"{_OLMOE}:158 qkv_proj bias=False"),
              "o_bias": _fixed(False, f"{_OLMOE}:169 o_proj bias=False"),
              "experts": _k("num_experts", source=f"{_OLMOE}:94-103 FusedMoE(num_experts)"),
              "topk": _k("num_experts_per_tok", source=f"{_OLMOE}:94-103 FusedMoE(top_k)"),
              "renormalize": _fixed(False, f"{_OLMOE}:100 FusedMoE(renormalize=False)"),
              "moe_width": _k("intermediate_size", source=f"{_OLMOE}:94-103 FusedMoE(intermediate_size)"),
              "shared": _fixed(0, f"{_OLMOE} OlmoeMoE: no shared expert"),
              "routed_scale": _fixed(1.0, f"{_OLMOE} OlmoeMoE: the top-k weights unscaled"),
              "moe_reduces": _fixed(True, f"{_OLMOE} OlmoeMoE: FusedMoEFactory's reduce_results left True")},
        requires={**_SILU, "sliding_window": (None,)}, unquantized=(), unbuilt=(), parameters=_MOE_PARAMETERS),
    "qwen3_moe": Architecture(
        model_type="qwen3_moe", vllm_class="Qwen3MoeForCausalLM", attention=("gqa",), ffn=("moe",), norm="rms", norms=2,
        qk_norm="head", router="softmax", window="none", gated=True, rope_interleaved=False, embed_scale=False,
        keys={**_BASE,
              "theta": _k("rope_theta", "rope_parameters.rope_theta",
                          source=f"{_Q3MOE}:357-368 get_rope(rope_parameters) as config.json states them"),
              "qkv_bias": _k("attention_bias", fallback=False, source=f"{_Q3MOE}:368 getattr(config, 'attention_bias')"),
              "o_bias": _fixed(False, f"{_Q3MOE} o_proj bias=False"),
              "experts": _k("num_experts", source=f"{_Q3MOE}:198-210 FusedMoE(num_experts)"),
              "topk": _k("num_experts_per_tok", source=f"{_Q3MOE}:198-210 FusedMoE(top_k)"),
              "renormalize": _k("norm_topk_prob", source=f"{_Q3MOE}:206 FusedMoE(renormalize=config.norm_topk_prob)"),
              "moe_width": _k("moe_intermediate_size", source=f"{_Q3MOE}:186-190 the experts' width"),
              "shared": _fixed(0, f"{_Q3MOE}:175-197 a shared expert only for shared_expert_intermediate_size > 0"),
              "routed_scale": _fixed(1.0, f"{_Q3MOE} FusedMoE: the top-k weights unscaled"),
              "moe_reduces": _fixed(True, f"{_Q3MOE} Qwen3MoeSparseMoeBlock: FusedMoEFactory's reduce_results left True"),
              "attention_reduces": _fixed(True, f"{_Q3MOE}:289-295 o_proj = RowParallelLinear(reduce_results=True)")},
        requires={**_SILU, "use_sliding_window": (None, False), "mlp_only_layers": (None, []),
                  "decoder_sparse_step": (None, 1), "shared_expert_intermediate_size": (None, 0)},
        unquantized=(), unbuilt=(), parameters=_MOE_PARAMETERS),
    "glm_moe_dsa": Architecture(
        model_type="glm_moe_dsa", vllm_class="GlmMoeDsaForCausalLM", attention=("sparse_mla",), ffn=("mlp", "moe"),
        norm="rms", norms=2, qk_norm="none", router="sigmoid_bias", window="none", gated=True, rope_interleaved=True,
        embed_scale=False,
        keys={**_BASE,
              "theta": _k("rope_theta", "rope_parameters.rope_theta", source=f"{_DSA_ATTN}:263-268 get_rope(rope_parameters)"),
              "q_latent": _k("q_lora_rank", source=f"{_DSA_ATTN}:137 q_lora_rank"),
              "kv_latent": _k("kv_lora_rank", source=f"{_DSA_ATTN}:138,177-180 kv_lora_rank"),
              "nope": _k("qk_nope_head_dim", source=f"{_DSA_ATTN}:134,144 qk_nope_head_dim"),
              "rope": _k("qk_rope_head_dim", source=f"{_DSA_ATTN}:135,263-268 get_rope(qk_rope_head_dim, is_neox_style=False)"),
              "v_head": _k("v_head_dim", source=f"{_DSA_ATTN}:136,255-256 o_proj over heads * v_head_dim"),
              "index_heads": _k("index_n_heads", source=f"{_DSA_ATTN}:63 DeepseekV32Indexer.n_head"),
              "index_dim": _k("index_head_dim", source=f"{_DSA_ATTN}:64 DeepseekV32Indexer.head_dim"),
              "index_topk": _k("index_topk", source=f"{_DSA_ATTN}:62 DeepseekV32Indexer.topk_tokens"),
              "index_freq": _k("index_topk_freq", fallback=1, source=f"{_DSA_ATTN}:161-168 skip_topk rule"),
              "index_offset": _k("index_skip_topk_offset", fallback=2, source=f"{_DSA_ATTN}:164-168 skip_topk rule"),
              "index_interleaved": _k("indexer_rope_interleave", fallback=False,
                                      source=f"{_DSA_ATTN}:236,270-276 get_rope(is_neox_style=not indexer_rope_interleave)"),
              "index_eps": _fixed(1e-6, f"{_DSA_ATTN}:84 k_norm = LayerNorm(head_dim, eps=1e-6)"),
              "dense_layers": _k("first_k_dense_replace", source=f"{_DSA}:85-108 DeepseekV2MLP below, DeepseekV2MoE from it on"),
              "experts": _k("n_routed_experts", source=f"{_DSV2}:317-321,373 GateLinear(hidden, n_routed_experts)"),
              "topk": _k("num_experts_per_tok", source=f"{_DSV2}:373 FusedMoE(top_k)"),
              "renormalize": _k("norm_topk_prob", source=f"{_DSV2}:377 renormalize=config.norm_topk_prob"),
              "moe_width": _k("moe_intermediate_size", source=f"{_DSV2}:376 FusedMoE(intermediate_size)"),
              "shared": _k("n_shared_experts", source=f"{_DSV2}:355-368 shared_experts of moe_intermediate_size * n"),
              "routed_scale": _k("routed_scaling_factor", source=f"{_DSA}:98 the router scales the top-k weights"),
              "moe_reduces": _fixed(False, f"{_DSA} DeepseekV2MoE(reduce_results=False): the next norm sums it"),
              "attention_reduces": _fixed(False, f"{_DSA_ATTN}:259 o_proj reduce_results=False; {_DSA}:144-150 the "
                                                 "post-attention norm sums it"),
              "mlp_reduces": _fixed(False, f"{_DSA}:101-108 DeepseekV2MLP(reduce_results=False): the next norm sums it"),
              "draft_layers": _k("num_nextn_predict_layers", fallback=0, source="vllm/models/deepseek_v32/nvidia/mtp.py"),
              "index_share": _k("index_share_for_mtp_iteration", fallback=False,
                                source="vllm/v1/worker/gpu/spec_decode/mtp/speculator.py:28-58 later draft passes reuse "
                                       "the first pass's selection only where set"),
              "indexer_types": _k("indexer_types", fallback=Derived(rule="the skip_topk rule"),
                                  source=f"{_DSA_ATTN}:161-168 (vLLM reads the rule; the list must agree with it)")},
        requires={**_SILU, "n_group": (None, 1), "topk_group": (None, 1), "scoring_func": ("sigmoid",),
                  "topk_method": ("noaux_tc",), "moe_layer_freq": (None, 1), "index_topk_pattern": (None,),
                  "attention_bias": (None, False), "sliding_window": (None,)},
        parameters={"embed": "model.embed_tokens.weight", "norm": "model.norm.weight", "lm_head": "lm_head.weight",
                    "cos_sin": "model.layers.0.self_attn.rotary_emb.cos_sin_cache", "layer": "model.layers.{layer}.",
                    **_GLM_LAYER, "draft": "model.layers.{layer}.mtp_block.",
                    "enorm": "model.layers.{layer}.enorm.weight", "hnorm": "model.layers.{layer}.hnorm.weight",
                    "eh_proj": "model.layers.{layer}.eh_proj.weight",
                    "head_norm": "model.layers.{layer}.shared_head.norm.weight"},
        unquantized=("eh_proj",), unbuilt=("self_attn.indexers_proj",)),
}
"""Every architecture `describe` knows, by config.json's ``model_type``."""
