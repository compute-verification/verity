"""One token through any model vLLM loaded, as a graph.

`export` asks nothing of the model but what vLLM asks: `forward` on token numbers and positions, then `compute_logits`.
Every attention layer reads its cache from an input, newest entry first, and hands back this token's entry. Weights, tables
and other buffers become inputs of the graph.
"""
import contextlib, types
import torch
import fixed_order


def attentions(model):
    from vllm.model_executor.layers.attention import Attention, MLAAttention
    return [m for m in model.modules() if isinstance(m, (Attention, MLAAttention))]


def entry(m):
    """The shapes of the two things a layer caches for a token."""
    if hasattr(m, "kv_lora_rank"):
        return (1, m.kv_lora_rank), (1, m.qk_rope_head_dim)
    return ((m.num_kv_heads, m.head_size),) * 2


def attention(m, cache, keep):
    """What an attention layer does for one token, given the older entries."""
    def with_old(*new):
        new = [t.reshape(shape) for t, shape in zip(new, entry(m))]
        keep(new)
        return [torch.cat([n[:, None], c], 1) for n, c in zip(new, cache)]

    def usual(q, key, value, *_, **__):
        return fixed_order.attend(q.view(m.num_heads, m.head_size), *with_old(key, value), m.impl.scale,
                                  m.impl.logits_soft_cap, m.impl.alibi_slopes).view(1, -1)

    def compressed(q, latent, turned, output_shape=None, **__):
        latents, turns = with_old(latent, turned)

        def read(query, *_):
            q = torch.cat(query, -1)[0]
            return fixed_order.attend(q, torch.cat([latents, turns], -1), latents, m.impl.scale)[None], None
        m.impl.forward_mqa = read  # the rest is vLLM's, as for a generated token
        one = types.SimpleNamespace(num_actual_tokens=1, num_decodes=1, num_prefills=0, num_decode_tokens=1, decode=True)
        try:
            return m.forward_impl(q, latent, turned, cache[0], one, output=torch.empty(output_shape or (1, m.num_heads * m.v_head_dim)))
        finally:
            del m.impl.forward_mqa
    return compressed if hasattr(m, "kv_lora_rank") else usual


class OneToken(torch.nn.Module):
    """(token, position, each layer's two caches) to (scores, each layer's two new entries)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, token, position, caches):
        from vllm.forward_context import override_forward_context
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunnerInterface
        layers, new = attentions(self.model), {}

        def keep(k):
            def once(made):
                assert k not in new, "a layer used twice"
                new[k] = made
            return once
        named = {m.layer_name: m for m in self.model.modules() if isinstance(m, MoERunnerInterface)}
        context = types.SimpleNamespace(no_compile_layers=named, all_moe_layers=list(named), moe_layer_index=0, dp_metadata=None)
        for k, m in enumerate(layers):
            m.forward = attention(m, caches[k], keep(k))
        try:
            with override_forward_context(context):
                scores = self.model.compute_logits(self.model.forward(input_ids=token, positions=position))
        finally:
            for m in layers:
                del m.forward
        assert len(new) == len(layers), "a layer not used"
        return scores, [new[k] for k in range(len(layers))]


@contextlib.contextmanager
def plain(model):
    """vLLM's parameters as ordinary tensors, which the exporter accepts."""
    with torch.inference_mode(False), torch.no_grad():
        for m in model.modules():
            for held in (m._parameters, m._buffers):
                for k, p in held.items():
                    if p is not None:
                        held[k] = torch.nn.Parameter(p.data.clone(), requires_grad=False) if held is m._parameters else p.clone()
        yield


def replay(model, graph, tokens):
    """The scores after each token, one token at a time. The graph needs two cached entries, so the module does the first two."""
    caches, out, one = [[torch.zeros(h, 0, w) for h, w in entry(m)] for m in attentions(model)], [], OneToken(model)
    with torch.no_grad():
        for n, token in enumerate(tokens):
            scores, new = (one if n < 2 else graph)(torch.tensor([token]), torch.tensor([n]), caches)
            caches = [[torch.cat([e[:, None], c], 1) for e, c in zip(*pair)] for pair in zip(new, caches)]
            out.append(scores[0])
    return out


def export(model, capacity):
    layers = attentions(model)
    for m in layers:
        window = getattr(m.impl, "sliding_window", None)
        assert window in (-1, None) or window >= capacity, "a sliding window"
    n = torch.export.Dim("n", min=2, max=capacity - 1)
    caches = [[torch.randn(heads, 7, width) for heads, width in entry(m)] for m in layers]
    with plain(model):
        return torch.export.export(OneToken(model), (torch.tensor([5]), torch.tensor([7]), caches), strict=False,
                                   dynamic_shapes=(None, None, [[{1: n}, {1: n}] for _ in layers])).run_decompositions()
