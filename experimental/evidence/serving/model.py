"""Any model vLLM loaded, as two graphs: one token to its hidden state, and a hidden state to scores.

`export` asks nothing of the model but what vLLM asks: `forward` on token numbers and positions, and `compute_logits`.
Every attention layer reads its cache from an input, newest entry first, and hands back the cache with this token's entry
in front. Weights, tables and other buffers become inputs of the graphs.

    model.py RECORDED DIR    write the program for a recorded run, as `record.py` is run
"""
import contextlib, sys, types
import torch
import fixed_order


def attentions(model):
    from vllm.model_executor.layers.attention import Attention, MLAAttention
    return [m for m in model.modules() if isinstance(m, (Attention, MLAAttention))]


def kind(model):
    """The type the model computes in."""
    return next(p.dtype for p in model.parameters() if p.is_floating_point())


def entry(m):
    """The shapes of the two things a layer caches for a token."""
    if hasattr(m, "kv_lora_rank"):
        return (1, m.kv_lora_rank), (1, m.qk_rope_head_dim)
    return ((m.num_kv_heads, m.head_size),) * 2


def attention(m, cache, keep, prompt=False):
    """What an attention layer does for one token, given the older entries. A layer with compressed entries has two
    routes in vLLM: one for rows of several tokens, which `prompt` takes, and one for rows of one."""
    def with_old(*new):
        joined = [torch.cat([t.reshape(heads, 1, width), c], 1) for t, (heads, width), c in zip(new, entry(m), cache)]
        keep(joined)
        return joined

    def usual(q, key, value, *_, **__):
        return fixed_order.attend(q.view(m.num_heads, m.head_size), *with_old(key, value), m.impl.scale,
                                  m.impl.logits_soft_cap, m.impl.alibi_slopes).view(1, -1)

    def compressed(q, latent, turned, output_shape=None, **__):
        latents, turns = with_old(latent, turned)

        def read(query, *_):
            q = torch.cat(query, -1)[0]
            return fixed_order.attend(q, torch.cat([latents, turns], -1), latents, m.impl.scale)[None], None

        def whole(q, kv_c, k_pe, kv_cache, meta, k_scale, output, output_scale=None):
            """vLLM's `forward_mha`, over the row's tokens so far, which are the entries in use."""
            i = m.impl
            kv_nope = i.kv_b_proj(latents[0])[0].view(-1, i.num_heads, i.qk_nope_head_dim + i.v_head_dim)
            k_nope, v = kv_nope.split([i.qk_nope_head_dim, i.v_head_dim], dim=-1)
            k = i._concat_k_nope_k_pe(k_nope, turns.transpose(0, 1))
            out = fixed_order.attend(q[0], k.transpose(0, 1), v.transpose(0, 1), i.scale)
            output.copy_(out.reshape(1, -1))
        # The rest is vLLM's, for a row of one token or of several.
        if prompt:
            m.impl.forward_mha = whole
            one = types.SimpleNamespace(num_actual_tokens=1, num_decodes=0, num_prefills=1, num_decode_tokens=0, prefill=True)
        else:
            m.impl.forward_mqa = read
            one = types.SimpleNamespace(num_actual_tokens=1, num_decodes=1, num_prefills=0, num_decode_tokens=1, decode=True)
        try:
            return m.forward_impl(q, latent, turned, cache[0], one, output=torch.empty(output_shape or (1, m.num_heads * m.v_head_dim), dtype=q.dtype))
        finally:
            vars(m.impl).pop("forward_mha", None), vars(m.impl).pop("forward_mqa", None)
    return compressed if hasattr(m, "kv_lora_rank") else usual


class OneToken(torch.nn.Module):
    """(token, position, each layer's two caches) to (hidden state, each layer's two caches afterwards, what accounting
    kernels answered)."""
    def __init__(self, model, prompt=False):
        super().__init__()
        self.model, self.prompt = model, prompt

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
            m.forward = attention(m, caches[k], keep(k), self.prompt)
        fixed_order.ANSWERS.clear()
        try:
            with override_forward_context(context):
                hidden = self.model.forward(input_ids=token, positions=position)
        finally:
            for m in layers:
                del m.forward
        assert len(new) == len(layers), "a layer not used"
        assert isinstance(hidden, torch.Tensor), "more than one hidden state"
        return hidden, [new[k] for k in range(len(layers))], list(fixed_order.ANSWERS)


class Scores(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, hidden):
        return self.model.compute_logits(hidden)


@contextlib.contextmanager
def plain(model):
    """vLLM's parameters as ordinary tensors, which the exporter accepts. A shared one stays shared."""
    made = {}
    with torch.inference_mode(False), torch.no_grad():
        for m in model.modules():
            for held in (m._parameters, m._buffers):
                for k, p in held.items():
                    if p is not None and id(p) not in made:
                        made[id(p)] = p, torch.nn.Parameter(p.data.clone(), requires_grad=False) if held is m._parameters else p.clone()
                    held[k] = None if p is None else made[id(p)][1]
        yield


def empty(model):
    return [[torch.zeros(heads, 0, width, dtype=kind(model)) for heads, width in entry(m)] for m in attentions(model)]


def window(m, capacity):
    """How many entries, this token's included, a layer attends to."""
    w = getattr(m.impl, "sliding_window", None)
    return capacity if w in (-1, None) or w >= capacity else w


def two_routes(model):
    return any(hasattr(m, "kv_lora_rank") for m in attentions(model))


def replay(model, traces, tokens, capacity, prompt=0):
    """The hidden state and scores after each token, one token at a time. A trace needs two cached entries, so the module
    does the first two tokens. A layer with a sliding window keeps one entry less than its window. The first `prompt`
    tokens are one row of several, which takes vLLM's other route where there is one."""
    forward, scores, *wide = (t.module() for t in traces)
    caches, out = empty(model), []
    rooms = [window(m, capacity) for m in attentions(model)]
    with torch.no_grad():
        for n, token in enumerate(tokens):
            several = wide and prompt > 1 and n < prompt
            f = OneToken(model, several) if n < 2 else wide[0] if several else forward
            hidden, caches, _ = f(torch.tensor([token]), torch.tensor([n]), caches)
            caches = [[t[:, :room - 1] for t in pair] for pair, room in zip(caches, rooms)]
            out.append((hidden[0], scores(hidden)[0]))
    return out


def export(model, capacity):
    """The traces: a token, its scores, and a token in a row of several where that differs."""
    layers = attentions(model)
    rooms = [window(m, capacity) for m in layers]
    assert min(rooms) >= 4, "a sliding window of less than four"
    dims = {room: torch.export.Dim(f"n{room}", min=2, max=room - 1) for room in rooms}
    given = torch.tensor([5]), torch.tensor([7]), [[torch.randn(heads, min(7, room - 1), width, dtype=kind(model)) for heads, width in entry(m)]
                                                       for m, room in zip(layers, rooms)]
    with plain(model):
        hidden, *_ = OneToken(model)(*given)
        trace = lambda prompt: torch.export.export(OneToken(model, prompt), given, strict=False, dynamic_shapes=(
            None, None, [[{1: dims[room]}] * 2 for room in rooms])).run_decompositions()
        scores = torch.export.export(Scores(model), (hidden,), strict=False).run_decompositions()
        return (trace(False), scores, *([trace(True)] if two_routes(model) else []))


def main(recorded, folder):
    """The files `check.py` needs for a recorded run of a model: the program, its weights, and one token at several
    cache lengths."""
    import json, case, from_torch, record
    run = json.load(open(recorded))
    c = case.config(run)

    def write_all(model):
        traces = export(model, c.positions)
        ours = from_torch.Model(c.positions, *traces)
        name = f"{folder}/{run['scenario']}"
        open(f"{name}.bin", "wb").write(from_torch.serving(c, ours))
        ours.numbers.astype("<u4").tofile(f"{name}.weights")
        open(f"{name}-token.bin", "wb").write(from_torch.one_token(ours))
        json.dump(list(token_cases(model, traces[0], ours)), open(f"{name}-token.json", "w"))
    record.engine(record.SCENARIOS[run["scenario"]]).apply_model(write_all)


def token_cases(model, forward, ours):
    """One token after 2, 7 and as many cached entries as fit. The weights are left out."""
    import from_torch
    torch.manual_seed(0)
    flat = lambda ts: [b for t in ts for b in from_torch.bits(t).tolist()]
    rooms = [ours.room(n) for n in ours.caches]
    for n in (2, 7, ours.capacity - 1):
        old = [[torch.randn(heads, min(n, window(m, ours.capacity) - 1), width, dtype=kind(model)) for heads, width in entry(m)]
               for m in attentions(model)]
        with fixed_order.InOrder(), torch.no_grad():
            hidden, new, _ = forward.module()(torch.tensor([5]), torch.tensor([n]), old)
        full = lambda pairs: flat(torch.cat([t[:, :room], torch.zeros(len(t), room - min(room, t.shape[1]), t.shape[2], dtype=t.dtype)], 1)
                                  for t, room in zip(ours.in_order([t for pair in pairs for t in pair]), rooms))
        yield {"inputs": [*full(old), 5, n], "outputs": [*flat([hidden]), *full(new)]}


if __name__ == "__main__":
    main(*sys.argv[1:])
