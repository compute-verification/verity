"""Layers that keep a state of one size instead of an entry for each token: short convolutions, Mamba and gated delta rule.

vLLM keeps each such layer's state in a block of its cache, and has kernels for a whole prompt and for one token. Here
each is one function of a token and the state before it, which both use, so a token's numbers do not depend on how its
prompt was cut. The sums run in the order written, and the state starts at zero.
"""
import contextlib, typing
import torch
from . import fixed_order

HELD = None  # while tracing: what a layer wrote, by the kind of state


class One(list):
    """A list of slots in the few ways vLLM's layers handle a tensor of them."""
    def flatten(self):
        return self

    def tolist(self):
        return list(self)

    def dim(self):
        return 1

    def size(self, _=None):
        return 1


def store(kind, states, slot, new):
    if HELD is None:
        states[slot] = new.to(states.dtype)
    else:
        HELD.setdefault(kind, []).append(new.to(states.dtype))


def softplus(x):
    return torch.where(x > 20, x, torch.log1p(torch.exp(x)))


def convolve(x, state, weight, bias, activation):
    """x is channels, and the state the channels' last inputs, the oldest first. Returns the output and the state after."""
    seen = torch.cat([state.float(), x.float().unsqueeze(-1)], -1)
    out = torch.bmm(weight.float().unsqueeze(1), seen.unsqueeze(-1)).view(-1)
    out = out if bias is None else out + bias.float()
    if activation in ("silu", "swish", True):
        out = torch.nn.functional.silu(out)
    return out.to(x.dtype), seen[:, 1:]


def ssm(x, dt, A, B, C, D, state, bias=None, z=None):
    """x is heads × width, dt heads × width or heads × 1, A over the state's shape, B and C heads × state size."""
    dt = softplus(dt.float() if bias is None else dt.float() + bias.float()).unsqueeze(-1)
    state = state.float() * torch.exp(A.float() * dt) + B.float().unsqueeze(1) * x.float().unsqueeze(-1) * dt
    out = (state * C.float().unsqueeze(1)).sum(-1) + x.float() * D.float()
    return (out if z is None else out * torch.nn.functional.silu(z.float())).to(x.dtype), state


def delta(q, k, v, a, b, A_log, bias, state):
    """The gated delta rule. The state is heads × key width × value width, with as many heads as v. Fewer keys are shared."""
    share = len(v) // len(k)

    def unit(x):
        x = x.float()
        x = x * (1 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-5))
        return x.unsqueeze(1).expand(-1, share, -1).reshape(len(v), 1, -1)
    q, k = unit(q), unit(k)
    kept = torch.exp(-torch.exp(A_log.float()) * softplus(a.float() + bias.float()))
    state = state.float() * kept.view(-1, 1, 1)
    change = (v.float().unsqueeze(1) - torch.bmm(k, state)) * torch.sigmoid(b.float()).view(-1, 1, 1)
    state = state + k.transpose(1, 2) * change
    return (torch.bmm(q, state) * q.shape[-1] ** -0.5).squeeze(1).to(v.dtype), state


def rows(starts, slots, held, count):
    """Each row's slot, whether it has a state, and its tokens. Without `starts`, each token is a row."""
    starts = range(count + 1) if starts is None else starts if isinstance(starts, list) else starts.tolist()
    held = [True] * (len(starts) - 1) if held is None else held if isinstance(held, list) else held.tolist()
    return zip(range(count) if slots is None else slots if isinstance(slots, list) else slots.flatten().tolist(), held, starts, starts[1:])


def conv_rows(x, weight, bias, conv_states, starts, slots, held, activation):
    """Tokens × channels."""
    out = []
    with fixed_order.ordered():
        for slot, has, start, end in rows(starts, slots, held, len(x)):
            state = conv_states[slot] if has else torch.zeros_like(conv_states[slot])
            for t in range(start, end):
                made, state = convolve(x[t], state, weight, bias, activation)
                out.append(made)
            store("conv", conv_states, slot, state)
    return torch.stack(out)


def conv_prompt(x, weight, bias, conv_states, query_start_loc, cache_indices=None, has_initial_state=None, activation="silu", **_):
    return conv_rows(x.transpose(0, 1), weight, bias, conv_states, query_start_loc, cache_indices, has_initial_state, activation).transpose(0, 1)


def conv_token(x, conv_state, weight, bias=None, activation=None, conv_state_indices=None, num_accepted_tokens=None, **_):
    assert num_accepted_tokens is None, "drafted tokens"
    return conv_rows(x, weight, bias, conv_state, None, conv_state_indices, None, activation)


def ssm_token(state, x, dt, A, B, C, D=None, dt_bias=None, z=None, dt_softplus=False, state_batch_indices=None,
              dst_state_batch_indices=None, out=None, num_accepted_tokens=None, **_):
    """Mamba's own layers have one head, and a step for each channel. Mamba 2's have a step for each head."""
    assert dt_softplus and num_accepted_tokens is None
    slots = range(len(x)) if state_batch_indices is None else state_batch_indices.flatten().tolist()
    after = slots if dst_state_batch_indices is None else dst_state_batch_indices.flatten().tolist()
    with fixed_order.ordered():
        for t, (old, new) in enumerate(zip(slots, after)):
            if x.dim() == 2:
                made, now = ssm(x[t:t + 1], dt[t:t + 1], A[None], B[t:t + 1], C[t:t + 1], D[None], state[old][None], dt_bias[None],
                                None if z is None else z[t:t + 1])
                made, now = made[0], now[0]
            else:
                made, now = heads(x[t], dt[t][:, :1], A[:, :1, :1], B[t], C[t], D[:, :1], state[old], dt_bias[:, :1])
            store("ssm", state, new, now)
            out[t:t + 1] = made[None]
    return out


def heads(x, dt, A, B, C, D, state, bias):
    """B and C come for each group of heads."""
    each = lambda t: t.unsqueeze(1).expand(-1, len(x) // len(t), -1).reshape(len(x), -1)
    return ssm(x, dt, A, each(B), each(C), D, state, bias)


def scan_prompt(u, ssm_states, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, query_start_loc=None,
                cache_indices=None, has_initial_state=None, **_):
    """Mamba's prompt. Every tensor is channels × tokens."""
    assert delta_softplus
    out = torch.empty_like(u)
    with fixed_order.ordered():
        for slot, has, start, end in rows(query_start_loc, cache_indices, has_initial_state, u.shape[1]):
            state = (ssm_states[slot] if has else torch.zeros_like(ssm_states[slot]))[None]
            for t in range(start, end):
                one = lambda m: m[:, t][None]
                made, state = ssm(one(u), one(delta), A[None], one(B), one(C), D[None], state, delta_bias[None], None if z is None else one(z))
                out[:, t] = made[0]
            store("ssm", ssm_states, slot, state[0])
    return out


def chunk_prompt(x, dt, A, B, C, chunk_size, cu_seqlens=None, out=None, D=None, z=None, dt_bias=None, initial_states=None,
                 dt_softplus=False, state_dtype=None, **_):
    """Mamba 2's prompt."""
    assert dt_softplus and z is None
    states = []
    with fixed_order.ordered():
        starts = cu_seqlens.tolist()
        for r, (start, end) in enumerate(zip(starts, starts[1:])):
            state = torch.zeros(*x.shape[1:], B.shape[-1]) if initial_states is None else initial_states[r]
            for t in range(start, end):
                out[t], state = heads(x[t], dt[t][:, None], A[:, None, None], B[t], C[t], D[:, None], state, dt_bias[:, None])
            states.append(state.to(state_dtype or x.dtype))
    return torch.stack(states)


def delta_rows(qkv, b, a, out, layer_name):
    """vLLM's `cpu_gdn_attention_core`: the layer's convolution, then its rule."""
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import _resolve_layer_name
    context = get_forward_context()
    layer = context.no_compile_layers[_resolve_layer_name(layer_name)]
    if context.attn_metadata is None:  # vLLM warming up
        return
    meta = context.attn_metadata[layer.prefix]
    assert meta.spec_sequence_masks is None and meta.num_accepted_tokens is None, "drafted tokens"
    conv, states = layer.kv_cache
    conv = conv if len(conv[0]) == len(layer.conv1d.weight) else conv.transpose(1, 2)
    starts, slots, held = meta.non_spec_query_start_loc, meta.non_spec_state_indices_tensor, meta.has_initial_state
    if held is not None:  # rows of generated tokens come first, and have one
        held = [r < meta.num_decodes or has for r, has in enumerate(held.tolist())]
    count = starts.tolist()[-1]
    qkv = conv_rows(qkv[:count], layer.conv1d.weight.view(len(layer.conv1d.weight), -1), layer.conv1d.bias, conv, starts, slots, held, layer.activation)
    with fixed_order.ordered():
        for slot, has, start, end in rows(starts, slots, held, count):
            old = states[slot]
            shape = old.shape
            state = (old if has else torch.zeros_like(old)).reshape(shape[0], shape[2], shape[1])
            for t in range(start, end):
                q, k, v = (m.reshape(-1, m.shape[-1]) for m in layer.rearrange_mixed_qkv(qkv[t:t + 1]))
                made, state = delta(q, k, v, a[t], b[t], layer.A_log, layer.dt_bias, state)
                out[t:t + 1] = made[None]
            store("ssm", states, slot, state.reshape(shape))


def is_state(m):
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    return isinstance(m, MambaBase)


@contextlib.contextmanager
def token(m, cache):
    """While it lasts, the layer reads `cache` for the one token it is given. Yields what vLLM tells a layer about a pass, and
    a list that gets the state afterwards."""
    global HELD
    builder = m.get_attn_backend().get_builder_cls()
    cls = getattr(builder, "metadata_cls", None) or typing.get_type_hints(builder.build)["return"]
    meta = cls.__new__(cls)
    vars(meta).update(dict.fromkeys(cls.__dataclass_fields__), num_prefills=0, num_prefill_tokens=0, num_decodes=1, num_decode_tokens=1,
                      num_actual_tokens=1, state_indices_tensor=One([0]), state_indices_tensor_d=One([0]), non_spec_state_indices_tensor=One([0]),
                      non_spec_query_start_loc=One([0, 1]))
    old, after = m.kv_cache, []
    m.kv_cache, HELD = tuple(c[None] for c in cache), {}
    try:
        yield meta, after
        # A layer with several convolutions keeps their states in one, by channel.
        made = [torch.cat(HELD[k]) if k == "conv" else HELD[k][0] for k in ("conv", "ssm") if k in HELD]
        assert len(HELD.get("ssm", [0])) == 1, "a state written twice"
        assert len(made) == len(cache), "a state not written"
        after.extend(t if t.shape == c.shape else t.transpose(0, 1) for t, c in zip(made, cache))
        assert [t.shape for t in after] == [c.shape for c in cache]
    finally:
        m.kv_cache, HELD = old, None


def install():
    from vllm.model_executor.layers.mamba import mamba_mixer, mamba_mixer2, short_conv
    from vllm.model_executor.layers.mamba.ops.cpu import causal_conv1d, gdn_attention
    causal_conv1d.causal_conv1d_fn_cpu, causal_conv1d.causal_conv1d_update_cpu = conv_prompt, conv_token
    for m in (mamba_mixer, mamba_mixer2):
        m.causal_conv1d_fn, m.causal_conv1d_update, m.selective_state_update = conv_prompt, conv_token, ssm_token
    mamba_mixer.selective_scan_fn = scan_prompt
    mamba_mixer2.mamba_chunk_scan_combined_varlen = chunk_prompt
    # vLLM hides these layers' arithmetic in operations of its own. Here they are the functions those would call.
    ops = torch.ops.vllm
    ops.short_conv, ops.mamba_mixer, ops.mamba_mixer2 = short_conv.short_conv, mamba_mixer.mamba_mixer, mamba_mixer2.mamba_mixer2
    gdn_attention.register_cpu_gdn_attention_ops = lambda: setattr(ops, "cpu_gdn_attention_core", delta_rows)
