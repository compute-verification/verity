"""The model configuration a checkpoint's HF `config.json` derives (`derive_config`), its refusals, and the MLA families'
parameter-name map (`mla_weight_field`): what the compiler and the fold both read."""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from op_circuits.registry import b1
from verity_vllm.engine.profiles import family_facts as FF
from verity_vllm.program import model as analytic

ATTN_SCALES = r"(k_scale|v_scale|q_scale|prob_scale|_k_scale|_v_scale|_q_scale|_prob_scale)"
MOE_ARCHES = frozenset({"moe", "dsa-moe"})
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
COS_SIN_BUFFER = "self_attn.rotary_emb.cos_sin_cache"

#: `topkGating<VPT, NUM_EXPERTS, WARPS_PER_CTA, BYTES_PER_LDG, WARP_SIZE, ...>`: values per thread for bf16 gating logits -- 16-byte loads
#: = 8 bf16 words per thread-vector, ONE vector per thread while E <= 8 * 32 (`VECs_PER_THREAD = max(1, E / (ELTS_PER_LDG * WARP_SIZE))`), so
#: VPT = 8 at E = 64 (OLMoE; bit-exact on the recorded topk_softmax cases) and at E = 128 (Qwen3-30B-A3B; the frontend's
#: `vllm_moe.TOPK_SOFTMAX_VPT[bf16]`, the same 8 the Build of record bound -- `MoeRouterTopKNorm_v1{E=128,TOPK=8,VPT=8}`).
ROUTER_VPT_BY_E: dict[int, int] = {64: 8, 128: 8}


def with_geometry(config: dict[str, Any]) -> dict[str, Any]:
    """`C` plus the derived FA2 static: `BN = b1.fa2_kblock_n(D)` (128 at head dim 64 — SmolLM2; 64 at head dim 128 —
    Qwen2.5-1.5B)."""
    C = dict(config)
    C["BN"] = b1.fa2_kblock_n(C["D"])
    return C


def moe_width_key(cfg: dict[str, Any]) -> str | None:
    fam = FF.facts_for(cfg)
    k = fam.get("moe_width_key")
    return k if k and cfg.get(k) is not None else None


def sharded_keys(cfg: dict[str, Any]) -> tuple[str, ...]:
    """The HF keys vLLM's parallel layers divide by the world: heads, kv heads, the MLP (or expert) width, the vocabulary."""
    return ("num_attention_heads", "num_key_value_heads", moe_width_key(cfg) or "intermediate_size", "vocab_size")


def rank_hf_config(cfg: dict[str, Any], world: int) -> dict[str, Any]:
    """The rank-local HF configuration (`world` = 1: the full one, with the experts' width as `intermediate_size` for MoE families)."""
    out = dict(cfg)
    if "num_key_value_heads" not in out or out["num_key_value_heads"] is None:
        out["num_key_value_heads"] = out["num_attention_heads"]
    if world > 1:
        if not out.get("head_dim"):
            out["head_dim"] = int(out["hidden_size"]) // int(out["num_attention_heads"])   # the FULL model's head width: a rank keeps it
        for k in sharded_keys(cfg):
            if k == "num_key_value_heads" and out[k] < world and world % out[k] == 0:
                out[k] = 1          # QKVParallelLinear: each key/value head on world // heads ranks (num_kv_head_replicas)
                continue
            if out[k] % world:
                raise ValueError(f"{k}={out[k]} is not divisible by the world {world}")
            out[k] = out[k] // world
    mk = moe_width_key(cfg)
    if mk:
        out["intermediate_size"] = out[mk]
    return out


def effective_sliding_window(cfg: dict[str, Any]) -> int | None:
    """The `sliding_window` vLLM's model code sees: the config key, unless the family gates it (Qwen2's `use_sliding_window: false`)."""
    gate = FF.FAMILY_FACTS.get(FF.family_of(cfg), {}).get("sliding_window_gate")
    if gate is not None and not cfg.get(gate):
        return None
    return cfg.get("sliding_window") or None


def _quant_config_for_profile(cfg: dict[str, Any], arch: str) -> dict[str, Any] | None:
    """The checkpoint quantization contract that generic ``config_of`` validates.

    GLM-5.3 deliberately keeps its DSA projections, norms, biases, embeddings,
    lm_head, and MoE gates in their served non-FP8 dtypes.  Their profile and
    Build rules model those roles separately; ``quant_refusal`` still checks
    the block-FP8 scheme and that every MoE router is kept in bf16.
    """
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict) or arch != "dsa-moe":
        return qc
    routers = [f"model.layers.{n}.mlp.gate" for n in range(int(cfg.get("num_hidden_layers") or 0))]
    return {**qc, "modules_to_not_convert": routers}


def structural_refusal(cfg: dict[str, Any]) -> str | None:
    """None when the family facts table describes the configuration's vLLM implementation; else why it is not served."""
    fam = FF.family_of(cfg)
    if fam in FF.RETIRED:
        return FF.RETIRED[fam]
    if fam not in FF.FAMILY_FACTS:
        return f"model_type {fam!r} is not in the family facts table {FF.FAMILIES} (needs its own mechanism record)"
    arch = FF.FAMILY_FACTS[fam]["arch"]
    if arch == "dsa-moe":
        if int(cfg.get("n_group", 1) or 1) != 1 or int(cfg.get("topk_group", 1) or 1) != 1:
            return f"{fam}: n_group={cfg.get('n_group')!r} topk_group={cfg.get('topk_group')!r}: the sigmoid router is stated over one expert group"
        if (cfg.get("rope_scaling") or {}).get("rope_type", "default") not in ("default", None):
            return f"{fam}: rope_scaling={cfg.get('rope_scaling')!r}: the MLA profile states the default (unscaled) rotary table"
    if effective_sliding_window(cfg) and "dense2" not in (FF.FAMILY_FACTS[fam].get("patterns") or ()):
        # only families whose vLLM code hands the window to FA2 as an inert `window_size_left >= max_seqlen_k` (Phi-3, Gemma-2: the
        # inert-window scope decides from the LAUNCH) are served; any other windowed configuration is outside the pinned splitkv patterns
        return f"sliding_window={cfg['sliding_window']!r}: windowed attention is outside the pinned FA2 splitkv patterns"
    if FF.FAMILY_FACTS[fam]["rules"].get("qk_norm") == "head" and not cfg.get("head_dim"):
        return f"{fam} without head_dim in config.json: the per-head q/k norm width is not derivable"
    if arch in MOE_ARCHES:
        if cfg.get("mlp_only_layers"):
            return f"mlp_only_layers={cfg['mlp_only_layers']!r}: the MoE profile states every layer as a fused-MoE layer"
        if int(cfg.get("decoder_sparse_step", 1) or 1) != 1:
            return f"decoder_sparse_step={cfg['decoder_sparse_step']!r}: the MoE profile states every layer as a fused-MoE layer"
        E = cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts")
        if not E:
            return "MoE family without num_experts, num_local_experts, or n_routed_experts in config.json"
    why = analytic.quant_refusal(_quant_config_for_profile(cfg, arch), cfg)
    if why:
        return why
    return None


def router_vpt_bf16(E: int) -> int:
    """`topkGatingSoftmax<T=bf16, EXPERTS=E>`'s values per thread (vLLM csrc/moe/topk_softmax_kernels.cu): 16-byte loads = `ELTS_PER_LDG =
    min(16, sizeof(T) * E) / sizeof(T)` bf16 words, `VECs_PER_THREAD = max(1, E / (ELTS_PER_LDG * 32))`, `VPT = ELTS_PER_LDG * VECs_PER_THREAD`.
    8 at E = 64 (OLMoE, bit-exact on the recorded cases) and at E = 128 (Qwen3-30B-A3B, the Build's binding); `ROUTER_VPT_BY_E` where it has
    the entry -- the two must agree (asserted), the rule covers the tiny test configurations."""
    if E <= 0 or E & (E - 1):
        raise ValueError(f"E={E}: the router kernel is instantiated for powers of two only")
    elts = min(8, E)
    vpt = elts * max(1, E // (elts * 32))
    if E in ROUTER_VPT_BY_E and ROUTER_VPT_BY_E[E] != vpt:
        raise ValueError(f"E={E}: router_vpt_bf16 gives {vpt}, ROUTER_VPT_BY_E pins {ROUTER_VPT_BY_E[E]}")
    return vpt


def derive_config(cfg: dict[str, Any], *, repo: str | None, revision: str | None, world: int = 1) -> tuple[dict[str, Any], dict[str, str]]:
    """`analytic.config_of` over the (rank-local) HF configuration with the family's rules and hand facts, plus FA2 geometry; fail-closed."""
    why = structural_refusal(cfg)
    if why:
        raise ValueError(why)
    fam = FF.facts_for(cfg)
    rcfg = rank_hf_config(cfg, world)
    analytic_cfg = dict(rcfg)
    analytic_cfg["quantization_config"] = _quant_config_for_profile(rcfg, fam["arch"])
    # the hand facts that config_of needs BEFORE deriving (none today) vs the ones that read C (derive: sqrt(H), rotary width): two passes
    C0, _ = analytic.config_of(analytic_cfg, model=repo, revision=revision, family_rules={FF.family_of(cfg): fam["rules"]})
    hand, hprov = FF.resolve_facts(rcfg, C0)
    C, prov = analytic.config_of(analytic_cfg, model=repo, revision=revision, family_rules={FF.family_of(cfg): fam["rules"]}, hand=hand)
    if rcfg.get("quantization_config"):
        C["quantization_config"] = dict(rcfg["quantization_config"])
    prov.update({k: v for k, v in hprov.items() if k in C})
    C["ROPE_THETA"] = float(C["ROPE_THETA"])                            # config.json writes 100000 or 100000.0; the profiles always said float
    if fam["arch"] == "dsa-moe":
        # the prefill FA2 call sees q / k at qk_nope + qk_rope and v padded to it; the decode path never reads D
        C["D"], prov["D"] = int(C["QK_NOPE"]) + int(C["QK_ROPE"]), "derived"
        C["ROT"], prov["ROT"] = int(C["QK_ROPE"]), "derived"
        C["QKV"], prov["QKV"] = int(C["Q_LORA"]) + int(C["KV_LORA"]) + int(C["QK_ROPE"]), "derived"
        if int(cfg["intermediate_size"]) % world:
            raise ValueError(f"intermediate_size={cfg['intermediate_size']} is not divisible by the world {world}")
        C["I_DENSE"], prov["I_DENSE"] = int(cfg["intermediate_size"]) // world, "hf-config"
        indexer_types = tuple(cfg.get("indexer_types") or ())
        if indexer_types:
            if len(indexer_types) < int(C["NL"]):
                raise ValueError(f"indexer_types has {len(indexer_types)} entries for NL={C['NL']}")
            C["INDEXER_LAYERS"], prov["INDEXER_LAYERS"] = tuple(i for i, kind in enumerate(indexer_types[:int(C["NL"])])
                                                                if kind == "full"), "hf-config"
    C = with_geometry(C)
    if fam["arch"] == "dsa-moe":
        mk = moe_width_key(cfg)
        if mk:
            C["MOE_I_FULL"], prov["MOE_I_FULL"] = int(cfg[mk]), "hf-config"
        C["ROUTER_VPT"], prov["ROUTER_VPT"] = router_vpt_bf16(int(C["NUM_EXPERTS"])), "derived"
        if C["V_HEAD"] > C["D"]:
            raise ValueError(f"V_HEAD={C['V_HEAD']} > D={C['D']}: the prefill pads v up to the q/k width, never down")
        if C["H"] % 64 or C["I"] % 32 or C["I_DENSE"] % 64:
            raise ValueError(f"H={C['H']} I={C['I']} I_DENSE={C['I_DENSE']}: the pinned GEMM tilings need K a multiple of 64 / 32 (fused_moe_kernel)")
    elif fam["arch"] == "moe":
        mk = moe_width_key(cfg)
        if mk:
            C["MOE_I_FULL"], prov["MOE_I_FULL"] = int(cfg[mk]), "hf-config"
        C["ROUTER_VPT"], prov["ROUTER_VPT"] = router_vpt_bf16(int(C["NUM_EXPERTS"])), "derived"
        if C["H"] % 64 or C["I"] % 32:
            raise ValueError(f"H={C['H']} I={C['I']}: the pinned GEMM tilings need K a multiple of 64 (dense) / 32 (fused_moe_kernel)")
    elif C["H"] % 64 or C["I"] % 64:
        raise ValueError(f"H={C['H']} I={C['I']}: the pinned Gemm tiling (BLOCK_SIZE_K 64) needs K a multiple of 64")
    if world > 1:
        C["WORLD"], prov["WORLD"] = int(world), "hand"
    return C, prov


#: `MLAAttention`'s absorbed up-projections: in a bf16 checkpoint views of `kv_b_proj.weight`'s own storage (W_UK_T = the k_nope rows
#: transposed, W_UV the v rows), so no Record field; in a block-FP8 one vLLM dequantises kv_b into a bf16 storage of their own, which
#: the Record carries as `w_uk_t` / `w_uv` (`mla_weight_field`); and its kv/q scale placeholders (`kv_cache_dtype=auto`: never read)
_KV_B = r"self_attn\.(?:mla_attn\.mla_attn\.)?(W_UK_T|W_UV)"
_KV_B_FIELD = {"W_UK_T": "w_uk_t", "W_UV": "w_uv"}
MLA_KV_B_VIEWS = re.compile(rf"^model\.layers\.(\d+)\.{_KV_B}$")
MLA_SCALES = re.compile(rf"^model\.layers\.\d+\.self_attn\.(?:mla_attn\.mla_attn\.)?{ATTN_SCALES}$")
#: the MTP draft model's parameters as vLLM names them: its own (`DRAFT_OWN`) beside its decoder layer, `mtp_block`
DRAFTER = re.compile(r"^drafter\.model\.layers\.(\d+)\.(?:(mtp_block)\.)?(.+)$")
DRAFT_OWN = {"enorm.weight": "enorm", "hnorm.weight": "hnorm", "eh_proj.weight": "eh_proj", "shared_head.norm.weight": "shared_head_norm"}


def mla_weight_field(cfg: dict[str, Any], C: dict[str, Any]) -> Callable[[str], tuple[str | int, ...] | None]:
    """The family's MLA parameter names (`params`: `layer` on every decoder layer, `dense` below FIRST_DENSE, `moe` from it on, `indexer`
    on the INDEXER_LAYERS) -> `analytic.mla_layer_weights_type` paths."""
    params = FF.facts_for(cfg)["params"]
    FD, NL = int(C["FIRST_DENSE"]), int(C["NL"])
    indexers = {layer: i for i, layer in enumerate(C.get("INDEXER_LAYERS") or ())}

    def draft_field(layer: int, block: bool, rest: str) -> tuple[str | int, ...] | None:
        if layer != NL:
            return None
        if not block:
            return ("draft", DRAFT_OWN[rest]) if rest in DRAFT_OWN else None
        if rest in params["indexer"]:
            return ("draft", "indexer", params["indexer"][rest]) if indexers else None
        if rest == "self_attn._k_scale":
            return ("draft", "layer", "k_scale") if C.get("KV_CACHE_FP8") else None
        if (v := re.match(rf"^{_KV_B}$", rest)) is not None:
            return ("draft", "layer", _KV_B_FIELD[v.group(1)]) if C.get("FP8_BLOCK") else None
        f = params["layer"].get(rest) or params["moe"].get(rest)
        return None if f is None else ("draft", "layer", f)

    def weight_field(name: str) -> tuple[str | int, ...] | None:
        if C.get("DRAFT_LAYER") and (d := DRAFTER.match(name)) is not None:
            return draft_field(int(d.group(1)), d.group(2) is not None, d.group(3))
        if name == "model.embed_tokens.weight":
            return ("embed",)
        if name == "lm_head.weight":
            return ("lm_head",)
        if name == "model.norm.weight":
            return ("norm",)
        m = LAYER_RE.match(name)
        if not m:
            return None
        layer, rest = int(m.group(1)), m.group(2)
        if layer >= NL:
            return None
        if rest == COS_SIN_BUFFER:
            return ("cos_sin",) if layer == 0 else None
        if rest in params["indexer"]:
            return ("indexers", indexers[layer], params["indexer"][rest]) if layer in indexers else None
        if rest == "self_attn._k_scale" and C.get("KV_CACHE_FP8"):
            return ("dense_layers", layer, "k_scale") if layer < FD else ("layers", layer - FD, "k_scale")
        if (v := MLA_KV_B_VIEWS.match(name)) is not None:
            return (("dense_layers", layer) if layer < FD else ("layers", layer - FD)) + (_KV_B_FIELD[v.group(2)],) \
                if C.get("FP8_BLOCK") else None
        f = params["layer"].get(rest) or params["dense" if layer < FD else "moe"].get(rest)
        if f is None:
            return None
        return ("dense_layers", layer, f) if layer < FD else ("layers", layer - FD, f)

    return weight_field
