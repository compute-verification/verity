"""Any model vLLM loaded, as two graphs: one token to its hidden state, and a hidden state to scores.

`export` asks nothing of the model but what vLLM asks: `forward` on token numbers and positions, and `compute_logits`.
Every attention layer reads its cache from an input, newest entry first, and hands back the cache with this token's entry
in front. A layer that keeps a state of one size reads and hands back that. Weights, tables and other buffers become inputs of the graphs.
"""
import contextlib, inspect, types
import torch
from . import accounting, fixed_order, recurrent, sparse


def attentions(model):
    from vllm.model_executor.layers.attention import Attention, MLAAttention
    """The layers that keep a cache. A layer that reads another's keeps none."""
    found = {}
    for m in model.modules():
        if (isinstance(m, (Attention, MLAAttention)) or place(m) == "read") and not shares(m) or sparse.is_indexer(m) or recurrent.is_state(m):
            # The exporter hands out a new stand-in each time a shared module is reached. They share its attributes.
            found.setdefault(id(vars(m)), m)
    return list(found.values())


def place(m):
    """The method in which an attention layer reads its cache. One that also makes its queries has it apart."""
    return "read" if hasattr(type(m), "read") else "forward"


def shares(m):
    """The name of the layer whose cache this one reads."""
    return getattr(m, "kv_sharing_target_layer_name", None)


def kind(model):
    """The type the model computes in."""
    return next(p.dtype for p in model.parameters() if p.is_floating_point())


def entry(m):
    """The shapes of what a layer caches for a token: two things, or an indexer's one. Or those of its state."""
    if recurrent.is_state(m):
        return tuple(map(tuple, m.get_state_shape()))
    if sparse.is_indexer(m):
        return (1, m.width),
    if hasattr(m, "kv_lora_rank"):
        return (1, m.kv_lora_rank), (1, m.qk_rope_head_dim)
    return (m.num_kv_heads, m.head_size), (m.num_kv_heads, m.head_size_v)


def attention(m, cache, keep, position, prompt=False):
    """What an attention layer does for one token, given the older entries. A layer with compressed entries has two
    routes in vLLM: one for rows of several tokens, which `prompt` takes, and one for rows of one."""
    def with_old(*new):
        joined = [torch.cat([t.reshape(heads, 1, width), c], 1) for t, (heads, width), c in zip(new, entry(m), cache)]
        keep(joined)
        return joined

    held = []

    def usual(q, key, value, *_, **__):
        if shares(m):
            held[:] = cache()
        elif key is not None:  # without one, the layer reads what it wrote for this token before
            held[:] = with_old(key, value)
        mask = fixed_order.chunked(position, held[0].shape[1], *m.impl.chunks) if m.impl.chunks else None
        return fixed_order.attend(q.view(m.num_heads, m.head_size), *held, m.impl.scale,
                                  m.impl.logits_soft_cap, m.impl.alibi_slopes, mask, m.impl.root, m.impl.sinks).view(1, -1)

    def compressed(q, latent, turned, output_shape=None, **__):
        latents, turns = with_old(latent, turned)

        def read(query, *_):
            q = torch.cat(query, -1)[0]
            mask = sparse.CHOICE[id(m.impl.topk_indices_buffer)] if m.impl.is_sparse else None
            return fixed_order.attend(q, torch.cat([latents, turns], -1), latents, m.impl.scale, mask=mask)[None], None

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
    if sparse.is_indexer(m):
        return sparse.traced(m, with_old)
    return compressed if hasattr(m, "kv_lora_rank") else usual


def stateful(m, cache, keep, context):
    """A layer with a state, run as it is on that state."""
    forward = type(m).forward

    def run(*args, **kwargs):
        with recurrent.token(m, cache) as (meta, after):
            context.no_compile_layers[m.prefix], context.attn_metadata[m.prefix] = m, meta
            out = forward(m, *args, **kwargs)
        keep(after)
        return out
    return run


class OneToken(torch.nn.Module):
    """(token, position, each layer's caches) to (hidden state, each layer's caches afterwards, what accounting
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
        context = types.SimpleNamespace(no_compile_layers=named, all_moe_layers=list(named), moe_layer_index=0, dp_metadata=None, attn_metadata={})
        for k, m in enumerate(layers):
            if recurrent.is_state(m):  # a request's first token finds none
                m.forward = stateful(m, [torch.where(position == 0, torch.zeros_like(c), c) for c in caches[k]], keep(k), context)
            else:
                setattr(m, place(m), attention(m, caches[k], keep(k), position, self.prompt))
        readers = [m for m in self.model.modules() if shares(m)]
        at = {m.layer_name: k for k, m in enumerate(layers) if hasattr(m, "layer_name")}
        for m in readers:
            m.forward = attention(m, lambda k=at[shares(m)]: new[k], None, position)
        accounting.TRACED = answers = []
        try:
            with override_forward_context(context):
                # What another worker's layers made, which some models insist on being told: none.
                more = {k: None for k in ("intermediate_tensors",) if k in inspect.signature(self.model.forward).parameters}
                hidden = self.model.forward(input_ids=token, positions=position, **more)
        finally:
            accounting.TRACED = None
            for m in layers + readers:
                vars(m).pop(place(m), None)
        self.answered = [(m, name, each) for m, name, each, _ in answers]
        assert len(new) == len(layers), "a layer not used"
        assert isinstance(hidden, torch.Tensor), "more than one hidden state"
        return hidden, [new[k] for k in range(len(layers))], [a for *_, a in answers]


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
        for m in model.modules():  # an attention layer's own copy of a parameter
            if (sinks := getattr(getattr(m, "impl", None), "sinks", None)) is not None and id(sinks) in made:
                m.impl.sinks = made[id(sinks)][1]
        yield


@contextlib.contextmanager
def whole():
    """While exporting, a parameter's `data` is the parameter: the exporter does not follow a tensor taken out of one."""
    from torch._subclasses.fake_tensor import FakeTensor
    FakeTensor.data = property(lambda t: t, lambda t, new: torch.Tensor.data.__set__(t, new))
    try:
        yield
    finally:
        del FakeTensor.data


def empty(model):
    return [[torch.zeros(s, dtype=d) for s, d in zip(entry(m), m.get_state_dtype())] if recurrent.is_state(m) else
            [torch.zeros(heads, 0, width, dtype=kind(model)) for heads, width in entry(m)] for m in attentions(model)]


def window(m, capacity):
    """How many entries, this token's included, a layer attends to."""
    w = getattr(getattr(m, "impl", None), "sliding_window", None)
    return capacity if w in (-1, None) or w >= capacity else w


def older(model, caches, capacity):
    """What the next token finds: a layer with a sliding window keeps one entry less than its window."""
    return [c if recurrent.is_state(m) else [t[:, :window(m, capacity) - 1] for t in c] for m, c in zip(attentions(model), caches)]


def two_routes(model):
    return any(hasattr(m, "kv_lora_rank") and not m.impl.is_sparse for m in attentions(model))


def replay(model, traces, tokens, capacity, prompt=0):
    """The hidden state and scores after each token, one token at a time. A trace needs two cached entries, so the module
    does the first two tokens. The first `prompt`
    tokens are one row of several, which takes vLLM's other route where there is one."""
    forward, scores, *wide = (t.module() for t in traces)
    caches, out = empty(model), []
    with torch.no_grad():
        for n, token in enumerate(tokens):
            several = wide and prompt > 1 and n < prompt
            f = OneToken(model, several) if n < 2 else wide[0] if several else forward
            hidden, caches, _ = f(torch.tensor([token]), torch.tensor([n]), caches)
            caches = older(model, caches, capacity)
            out.append((hidden[0], scores(hidden)[0]))
    return out


def export(model, capacity):
    """The traces: a token, its scores, and a token in a row of several where that differs."""
    layers = attentions(model)
    rooms = [window(m, capacity) for m in layers]
    assert min(rooms) >= 4, "a sliding window of less than four"
    dims = {room: torch.export.Dim(f"n{room}", min=2, max=room - 1) for room in rooms}
    given = torch.tensor([5]), torch.tensor([7]), [pair if recurrent.is_state(m) else [
        torch.randn(heads, min(7, room - 1), width, dtype=kind(model)) for heads, width in entry(m)] for m, room, pair in zip(layers, rooms, empty(model))]
    with plain(model), whole():
        token = OneToken(model)
        hidden, *_ = token(*given)
        model.verity_answers = token.answered
        trace = lambda prompt: torch.export.export(OneToken(model, prompt), given, strict=False, dynamic_shapes=(
            None, None, [[{} if recurrent.is_state(m) else {1: dims[room]}] * len(entry(m)) for m, room in zip(layers, rooms)])).run_decompositions()
        scores = torch.export.export(Scores(model), (hidden,), strict=False).run_decompositions()
        return (trace(False), scores, *([trace(True)] if two_routes(model) else []))
