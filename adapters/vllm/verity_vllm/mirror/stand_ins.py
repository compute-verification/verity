"""Plain versions of kernels that vLLM has only for GPUs, so that the models that need them run on a CPU.

Each says what vLLM's kernel computes for one token, with its constants, in the order written. A GPU kernel that takes a
prompt in chunks adds up in another order. So these show that a program is right about its model, not what a GPU gives.
"""
import sys
import torch
from vllm.forward_context import get_forward_context
from . import fixed_order, recurrent


def norm(x, weight, bias, eps, z=None, out=None, group_size=None, norm_before_gate=True, is_rms_norm=False, activation="swish"):
    """`layer_norm_fwd`: each group of a row normalized, and gated by z before or after."""
    assert is_rms_norm and bias is None, "a norm about the mean"
    kind, x = x.dtype, x.float()
    gate = None if z is None else torch.sigmoid(z.float()) if activation == "sigmoid" else z.float() * torch.sigmoid(z.float())
    with fixed_order.ordered():
        x = x if gate is None or norm_before_gate else x * gate
        groups = x.view(len(x), -1, group_size or x.shape[-1])
        x = (groups * torch.rsqrt((groups * groups).mean(-1, keepdim=True) + eps)).view(x.shape) * weight.float()
        x = x if gate is None or not norm_before_gate else x * gate
    return x.to(kind), None, None


def gated_norm(x, g, weight, bias, activation="swish", residual=None, prenorm=False, residual_in_fp32=False, eps=1e-6):
    assert residual is None and not prenorm
    return norm(x.reshape(-1, x.shape[-1]), weight, bias, eps, g.reshape(-1, x.shape[-1]), is_rms_norm=True, activation=activation)[0].view(x.shape)


def head_gate(A_log, a, b, dt_bias, allow_neg_eigval=False, **_):
    """`fused_olmo_hybrid_gdn_gating`: how much of each head's state is kept, as a logarithm, and how much is written."""
    with fixed_order.ordered():
        write = torch.sigmoid(b.float())
        return (-torch.exp(A_log.float()) * recurrent.softplus(a.float() + dt_bias))[None], (write * 2.0 if allow_neg_eigval else write)[None]


def key_gate(g, A, head_k_dim, g_bias=None, beta=1.0, threshold=20.0, lower_bound=None):
    """`fused_kda_gate`: how much of the state is kept for each place of each head's key, as a logarithm."""
    assert beta == 1.0 and threshold == 20.0
    with fixed_order.ordered():
        g = g.float() if g_bias is None else g.float() + g_bias.float()
        g, a = g.view(*g.shape[:-1], -1, head_k_dim), torch.exp(A.float()).view(-1, 1)
        return -a * recurrent.softplus(g) if lower_bound is None else lower_bound * torch.sigmoid(a * g)


def rule(q, k, v, kept, write, scale, unit, state):
    """`fused_recurrent_gated_delta_rule_fwd_kernel` for one token. The state is heads × value width × key width, with as
    many heads as v. Fewer keys are shared."""
    share = len(v) // len(k)

    def each(x):
        x = x.float()
        x = x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6) if unit else x
        return x.unsqueeze(1).expand(-1, share, -1).reshape(len(v), -1, 1)
    q, k = each(q) * scale, each(k)
    state = state.float() * torch.exp(kept.float()).view(len(v), 1, -1)
    change = (v.float().unsqueeze(-1) - torch.bmm(state, k)) * write.float().view(-1, 1, 1)
    state = state + change * k.transpose(1, 2)
    return torch.bmm(state, q).squeeze(-1).to(v.dtype), state


def rule_token(q, k, v, g, beta, scale=None, initial_state=None, inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None,
               num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, **_):
    """Rows of generated tokens. Their states are read and written where they are."""
    assert inplace_final_state and num_accepted_tokens is None, "drafted tokens"
    out, states = [], initial_state
    with fixed_order.ordered():
        for slot, _, start, end in recurrent.rows(cu_seqlens, ssm_state_indices, None, q.shape[1]):
            state = states[slot]
            for t in range(start, end):
                made, state = rule(q[0, t], k[0, t], v[0, t], g[0, t], beta[0, t], scale or k.shape[-1] ** -0.5, use_qk_l2norm_in_kernel, state)
                out.append(made)
            recurrent.store("ssm", states, slot, state)
    return torch.stack(out)[None], states


def rule_prompt(q, k, v, g, beta, scale=None, initial_state=None, cu_seqlens=None, use_qk_l2norm_in_kernel=False, **_):
    """Rows of prompts. Their states are given, and returned."""
    out, after = [], []
    with fixed_order.ordered():
        for r, _, start, end in recurrent.rows(cu_seqlens, None, None, q.shape[1]):
            state = initial_state[r]
            for t in range(start, end):
                made, state = rule(q[0, t], k[0, t], v[0, t], g[0, t], beta[0, t], scale or k.shape[-1] ** -0.5, use_qk_l2norm_in_kernel, state)
                out.append(made)
            after.append(state)
    return torch.stack(out)[None], torch.stack(after).to(initial_state.dtype)


def gates(raw_g, raw_beta, A_log, bias, lower_bound):
    """What Kimi's kernels do with the numbers they get before anything else."""
    with fixed_order.ordered():
        return key_gate(raw_g.flatten(-2), A_log, raw_g.shape[-1], bias, lower_bound=lower_bound), torch.sigmoid(raw_beta.float())


def raw_rule_prompt(q, k, v, raw_g, raw_beta, A_log, g_bias, lower_bound=None, output_final_state=True, **rest):
    """`chunk_kda_with_fused_gate`."""
    return rule_prompt(q, k, v, *gates(raw_g, raw_beta, A_log, g_bias, lower_bound), **rest)


def raw_rule_token(mixed_qkv, raw_g, raw_beta, A_log, dt_bias, lower_bound, initial_state, state_indices, scale=None):
    """`fused_recurrent_kda_packed_decode`: one generated token a row, its query, key and value side by side."""
    _, heads, width, keys = initial_state.shape
    q, k, v = mixed_qkv[:, :heads * (2 * keys + width)].split([heads * keys, heads * keys, heads * width], -1)
    q, k, v = (x.reshape(1, -1, heads, n) for x, n in ((q, keys), (k, keys), (v, width)))
    g, beta = gates(raw_g.reshape(1, -1, heads, keys), raw_beta.reshape(1, -1, heads), A_log, dt_bias, lower_bound)
    return rule_token(q, k, v, g, beta, scale, initial_state, ssm_state_indices=state_indices, use_qk_l2norm_in_kernel=True)


def linear(q, k, v, decay, state):
    """Linear attention for one token. The state is heads × key width × value width, and fades by each head's rate."""
    state = k.float().unsqueeze(-1) * v.float().unsqueeze(1) + decay * state
    return torch.bmm(q.float().unsqueeze(1), state).squeeze(1), state


def linear_token(q, k, v, kv_caches, slope_rate, slot_id, block_size=32):
    """`linear_decode_forward_triton`. Everything is tokens × heads × 1 × width."""
    out = []
    with fixed_order.ordered():
        decay = torch.exp(-slope_rate.float()).view(-1, 1, 1)
        for t, slot in enumerate(slot_id if isinstance(slot_id, list) else slot_id.tolist()):
            made, state = linear(q[t, :, 0], k[t, :, 0], v[t, :, 0], decay, kv_caches[slot])
            recurrent.store("ssm", kv_caches, slot, state)
            out.append(made.reshape(-1).to(q.dtype))
    return torch.stack(out)


def linear_prompt(q, k, v, slope_rate, block_size=256, kv_history=None):
    """`lightning_attention`. Everything is 1 × heads × tokens × width. Returns the state after as the last of a list."""
    out, state = [], kv_history[0]
    with fixed_order.ordered():
        decay = torch.exp(-slope_rate.float()).view(-1, 1, 1)
        for t in range(q.shape[2]):
            made, state = linear(q[0, :, t], k[0, :, t], v[0, :, t], decay, state)
            out.append(made)
    return torch.stack(out, 1)[None], state[None, :, None]


def idle_experts(expert_indices, expert_scales, num_experts, zero_expert_type, hidden_states):
    """`zero_experts_compute_triton`: what the chosen experts that do nothing give, which is the token itself, scaled."""
    assert zero_expert_type == "identity"
    out = torch.zeros_like(hidden_states)
    with fixed_order.ordered():
        for scale in torch.where(expert_indices < num_experts, 0.0, expert_scales).unbind(-1):
            out = out + hidden_states * scale.unsqueeze(-1)
    return out


def values_by_experts(config, hidden_states, w1, topk_weights, topk_ids, **_):
    """`fused_mova_impl`: each token's values are the chosen experts' matrices times it, through SiLU, weighted and added up."""
    fixed_order.note(len(w1), topk_ids)
    out = 0
    with fixed_order.ordered():
        for k in range(topk_ids.shape[1]):
            made = torch.bmm(w1.index_select(0, topk_ids[:, k]), hidden_states.unsqueeze(-1)).squeeze(-1)
            out = out + torch.nn.functional.silu(made) * topk_weights[:, k:k + 1].to(made.dtype)
    return out


def gathered(state, indices, has_initial_state):
    """`gather_initial_states`: the rows' states, zeros for a request's first tokens."""
    return torch.where(has_initial_state.view(-1, *[1] * (state.ndim - 1)), state[indices.long()], 0)


def scattered(state, src, indices, *_, **__):
    """`scatter_states`: each row's state put where the row keeps it."""
    for r, slot in enumerate(indices if isinstance(indices, list) else indices.tolist()):
        recurrent.store("ssm", state, slot, src[r])


def gemma_norm(self, x, residual=None):
    """FlashInfer's norm: its weight is one more than the parameter, and it is given what to add first."""
    from vllm import ir
    total = x if residual is None else x + residual
    out = ir.ops.rms_norm(total, self.weight.float() + 1.0, self.variance_epsilon)
    return out if residual is None else (out, total)


def turned(qkv, q_weight, k_weight, cos_sin_cache, positions, heads, kv_heads, rotary_dim, eps, *_, **__):
    """`fused_minimax_m3_qknorm_rope_kv_insert` without the caches: queries and keys normalized and turned, in place."""
    from vllm import ir
    rows, width = len(qkv), len(q_weight)
    cos, sin = cos_sin_cache[positions].float().unsqueeze(1).chunk(2, -1)

    def ready(x, weight):
        x = ir.ops.rms_norm(x.reshape(rows, -1, width), weight.float() + 1.0, eps).float()
        first, second, rest = x.split([rotary_dim // 2, rotary_dim // 2, width - rotary_dim], -1)
        return torch.cat([first * cos - second * sin, second * cos + first * sin, rest], -1).reshape(rows, -1).to(qkv.dtype)
    q, k, rest = qkv.split([heads * width, kv_heads * width, qkv.shape[1] - (heads + kv_heads) * width], -1)
    qkv.copy_(torch.cat([ready(q, q_weight), ready(k, k_weight), rest], -1))


def by_blocks(m3):
    """MiniMax-M3's sparse attention reads the `sparse_topk_blocks` blocks its indexer likes best. A request with no more
    blocks than that has all of them read, which is the usual attention. A longer one is refused."""
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.attention import Attention
    made = m3.MiniMaxM3SparseAttention.__init__

    def init(self, config, *args, cache_config=None, **kwargs):
        made(self, config, *args, cache_config=cache_config, **kwargs)
        cfg, vllm_config = config.sparse_attention_config, get_current_vllm_config()
        assert vllm_config.model_config.max_model_len <= cfg["sparse_topk_blocks"] * cfg["sparse_block_size"], "attention that leaves blocks out"
        del vllm_config.compilation_config.static_forward_context[self.layer_name]
        self.whole = Attention(self.num_heads, self.head_dim, self.scaling, num_kv_heads=self.num_kv_heads, cache_config=cache_config,
                               prefix=self.layer_name)

    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        turned(qkv, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache, positions, self.num_heads,
               self.num_kv_heads, self.rotary_emb.rotary_dim, self.q_norm.variance_epsilon)
        q, k, v, _ = qkv.split([self.q_size, self.kv_size, self.kv_size, 2 * self.index_q_size], -1)
        return self.o_proj(self.whole(q, k, v))[0]
    m3.MiniMaxM3SparseAttention.__init__, m3.MiniMaxM3SparseAttention.forward = init, forward
    m3.MiniMAXGemmaRMSNorm.forward = gemma_norm
    m3.MiniMaxM3Indexer = lambda **_: None
    m3.select_main_backend_and_impl_cls = lambda **_: (None, lambda *a, **k: None)


def mixes(residual, fn, scale, base, rms_eps, pre_eps, sinkhorn_eps, post_most, repeat, n_splits=1, norm_weight=None, norm_eps=0.0):
    """`mhc_pre`: a layer's input as a mix of the streams, and how its output and the streams mix after it. The streams'
    mix is made to add up to one along both sides, a side at a time."""
    from vllm import ir
    n, width, kind = *residual.shape[-2:], residual.dtype
    x = residual.float()
    flat = x.reshape(len(x), n * width)
    with fixed_order.ordered():
        size = torch.rsqrt((flat * flat).sum(-1, keepdim=True) / (n * width) + rms_eps)
        before, after, between = (torch.mm(flat, fn.t()) * size).split([n, n, n * n], -1)
        before = torch.sigmoid(before * scale[0] + base[:n]) + pre_eps
        after = torch.sigmoid(after * scale[1] + base[n:2 * n]) * post_most
        between = torch.softmax((between * scale[2] + base[2 * n:]).view(-1, n, n), -1) + sinkhorn_eps
        between = between / (between.sum(-2, keepdim=True) + sinkhorn_eps)
        for _ in range(repeat - 1):
            between = between / (between.sum(-1, keepdim=True) + sinkhorn_eps)
            between = between / (between.sum(-2, keepdim=True) + sinkhorn_eps)
        made = (before.unsqueeze(-1) * x).sum(1).to(kind)
    return after.unsqueeze(-1), between, made if norm_weight is None else ir.ops.rms_norm(made, norm_weight, norm_eps)


def mixed(x, residual, after, between):
    """`mhc_post`: the streams after a layer that gave x."""
    with fixed_order.ordered():
        return (torch.bmm(between.transpose(1, 2), residual.float()) + after * x.unsqueeze(1).float()).to(residual.dtype)


def mixed_and_mixes(self, x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                    hc_post_mult_value, sinkhorn_repeat, n_splits=1, tile_n=1, norm_weight=None, norm_eps=0.0):
    residual = mixed(x, residual, post_layer_mix, comb_res_mix)
    return residual, *mixes(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                            norm_weight=norm_weight, norm_eps=norm_eps)


def glm_rule_prompt(q, k, v, raw_g, beta, A_log, g_bias, safe_gate=False, lower_bound=-5.0, output_final_state=True, **rest):
    """GLM's `chunk_kda_with_fused_gate`. How much is written is given as it is used."""
    with fixed_order.ordered():
        kept = key_gate(raw_g.flatten(-2), A_log, raw_g.shape[-1], g_bias, lower_bound=lower_bound if safe_gate else None)
    return rule_prompt(q, k, v, kept, beta, **rest)


def glm_rule_token(q, k, v, g, beta, out=None, sigmoid_beta=False, a_log=None, g_bias=None, compute_gate=False, lower_bound=-5.0,
                   use_qk_l2norm_in_kernel=True, **rest):
    """GLM's `fused_recurrent_kda`."""
    assert sigmoid_beta and compute_gate
    made, states = rule_token(q, k, v, *gates(g, beta, a_log, g_bias, lower_bound), use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **rest)
    return made if out is None else out.copy_(made), states


def by_pools(glm):
    """GLM-5.3-Flash's sparse attention reads the `index_topk` tokens its indexer likes best, by pools of a few. vLLM gives
    a request with no more tokens than that all of them, which is the usual attention. A longer one is refused."""
    made = glm.Glm5NextModel.__init__

    def init(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_config
        most, config.index_topk = config.index_topk, None
        assert most is None or vllm_config.model_config.max_model_len <= most, "attention that leaves tokens out"
        made(self, vllm_config=vllm_config, prefix=prefix)
    glm.Glm5NextModel.__init__ = init


def latent_attention(self, positions, q, kv_c_normed, k_pe, attn_out):
    """Kimi's `MultiHeadLatentAttention._attention`, by the steps of vLLM's `MLAAttention`, which its kernels fuse."""
    if get_forward_context().attn_metadata is None:  # vLLM warming up
        attn_out.zero_()
        return
    if self.rotary_emb is not None:
        nope, turned = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
        turned, k_pe = self.rotary_emb(positions, turned, k_pe)
        q = torch.cat([nope, turned], -1)
    attn_out.copy_(self.read(q, kv_c_normed, k_pe, attn_out.shape))


def swap(module, **new):
    """Put each function in the place of vLLM's, also where another module has imported that by name."""
    for name, f in new.items():
        old = getattr(module, name)
        for m in list(sys.modules.values()):
            for k, held in list(vars(m).items()) if getattr(m, "__name__", "").startswith("vllm") else ():
                if held is old:
                    setattr(m, k, f)


def install():
    from vllm.model_executor import custom_op
    from vllm.third_party.flash_linear_attention.ops import chunk, fused_norm_gate, fused_recurrent, layernorm_guard
    custom_op.op_registry.pop("fused_rms_norm_gated")  # vLLM has it twice, in modules it never imports together
    from vllm.third_party.flash_linear_attention.ops import kda
    from vllm.model_executor.layers.mamba.gdn import olmo_gdn_linear_attn as olmo
    from vllm.model_executor.layers.mamba.ops import causal_conv1d
    from vllm.triton_utils import allocation
    swap(allocation, set_triton_allocator=lambda device: None)
    swap(causal_conv1d, causal_conv1d_fn=recurrent.conv_prompt, causal_conv1d_update=recurrent.conv_token)
    swap(layernorm_guard, layer_norm_fwd=norm)
    for m in (fused_norm_gate, kda):
        swap(m, rms_norm_gated=gated_norm)
    swap(olmo, fused_olmo_hybrid_gdn_gating=head_gate)
    swap(kda, fused_kda_gate=key_gate, chunk_kda=rule_prompt, fused_recurrent_kda=rule_token)
    swap(chunk, chunk_gated_delta_rule=rule_prompt)
    swap(fused_recurrent, fused_recurrent_gated_delta_rule=rule_token)
    torch.ops.vllm.olmo_hybrid_gdn_full_forward = olmo.olmo_hybrid_gdn_full_forward
    from vllm.model_executor.layers.fused_moe import fused_moe
    swap(fused_moe, zero_experts_compute_triton=idle_experts)
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router

    def chosen(score):
        def choose(weights, ids, order, logits, renormalize=False, bias=None, scale=1.0, **_):
            with fixed_order.ordered():
                weights, chosen = fixed_order.by_score(score(logits.float()), weights.shape[1], renormalize, bias, scale)
            return weights, chosen.to(ids.dtype)
        return choose
    swap(fused_topk_bias_router, vllm_topk_softmax=chosen(lambda x: x.softmax(-1)), vllm_topk_sigmoid=chosen(torch.sigmoid))
    from vllm.model_executor.layers.mamba.linear import bailing_linear_attn, minimax_linear_attn
    swap(minimax_linear_attn, linear_decode_forward_triton=linear_token, lightning_attention=linear_prompt)
    from vllm.model_executor.models import k2_horizon
    swap(k2_horizon, fused_mova_impl=values_by_experts)
    from vllm.model_executor.layers.mamba.ops import gather_initial_states
    swap(gather_initial_states, gather_initial_states=gathered)
    from vllm.models.kimi_k3.nvidia.ops.third_party import kda as kimi
    swap(kimi, chunk_kda_with_fused_gate=raw_rule_prompt, fused_recurrent_kda_packed_decode=raw_rule_token)
    from vllm.models.kimi_k3.nvidia import mla
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    theirs = mla.MultiHeadLatentAttention
    theirs._attention, theirs.read = latent_attention, MLAAttention.forward
    theirs.forward_impl = lambda self, *a, **k: MLAAttention.forward_impl(self, *a, **k)  # `fixed_order` replaces it later
    theirs.use_direct_call = True
    for other in ("use_pcp", "is_aiter_triton_fp4_bmm_enabled", "is_aiter_triton_fp8_bmm_enabled", "is_amx_bmm_enabled"):
        setattr(theirs, other, False)
    mla._gate_sigmoid_mul = lambda x, gate: x * torch.sigmoid(gate)
    from vllm.models.minimax_m3.nvidia import model as minimax_m3
    by_blocks(minimax_m3)
    import vllm.models.common.ops.fused_qk_rmsnorm
    from vllm import _custom_ops, ir
    swap(sys.modules["vllm.models.common.ops.fused_qk_rmsnorm"], fused_q_kv_rmsnorm=lambda q, kv, q_weight, kv_weight, eps:
         (ir.ops.rms_norm(q, q_weight, eps), ir.ops.rms_norm(kv, kv_weight, eps)))
    from vllm.model_executor.layers.mamba.ops import scatter_states
    swap(scatter_states, scatter_states=scattered)
    from vllm.model_executor.layers import mhc
    mhc.MHCPreOp.forward_native = lambda self, residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, \
        hc_post_mult_value, sinkhorn_repeat, **norm: mixes(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                                                          hc_post_mult_value, sinkhorn_repeat, **norm)
    mhc.MHCPostOp.forward_native = lambda self, *given: mixed(*given)
    mhc.MHCFusedPostPreOp.forward_native = mixed_and_mixes
    from vllm.models.glm5next.nvidia.ops.third_party import kda as glm_kda
    swap(glm_kda, chunk_kda_with_fused_gate=glm_rule_prompt, fused_recurrent_kda=glm_rule_token)
    from vllm.models.glm5next.nvidia import kda as glm_layer, model as glm
    glm_layer._cast_sigmoid = lambda x: torch.sigmoid(x.float())
    by_pools(glm)
    # A norm some models ask for by its kernel.
    swap(_custom_ops, rms_norm=lambda out, x, weight, eps: out.copy_(ir.ops.rms_norm(x, weight, eps)),
         fused_minimax_m3_qknorm_rope_kv_insert=turned)
    # Keys and values of different widths. `fixed_order` keeps and reads them, whatever their widths.
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    vllm_class = AttentionBackendEnum.get_class

    class Widths(CPUAttentionBackend):
        is_supported_on_current_device = classmethod(lambda cls, **_: True)
        set_head_size_v = classmethod(lambda cls, width: None)  # each layer knows its own
    AttentionBackendEnum.get_class = lambda kind, *a: Widths if kind.name.endswith("_DIFFKV") else vllm_class(kind, *a)
    # vLLM hides the arithmetic in operations of its own.
    torch.ops.vllm.linear_attention = minimax_linear_attn.linear_attention
    from vllm.model_executor.models import bailing_moe_v3
    torch.ops.vllm.bailing_v3_kda_attention = bailing_moe_v3.bailing_v3_kda_attention
