"""A Llama for the scheduler to run, with its layer and its last norm and projection traced from PyTorch.

    llama.py layer OUT           one 8-wide layer: OUT.bin, and OUT.json with inputs and results at several cache lengths
    llama.py run RECORDED OUT    the scheduler and the model together, for a recorded vLLM run: OUT.bin and OUT.weights

Needs torch and transformers. `check.py` runs both files with `serving-model`. The layers are Hugging Face's.
vLLM's have their own attention code. `fixed_order.py` is the same arithmetic as Python loops.
"""
import json, sys
import numpy as np
import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
import case, fixed_order, from_torch, record, scheduler
from frontend import Array, array, build, concat, gate, scan, shape, size, unpack, write
from from_torch import Translator, expand
from scheduler import Weights, advance, learn_count


class OneToken(torch.nn.Module):
    """One new token beside a cache of earlier ones. It returns its own cache entry too."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x, cos, sin, keys, values):
        new = []

        class Cache:
            def update(self, k, v, *_, **__):
                new.extend((k, v))
                return torch.cat([keys, k], 2), torch.cat([values, v], 2)
        out = self.layer(x, position_embeddings=(cos, sin), past_key_values=Cache(), attention_mask=None)
        return out[0] if isinstance(out, tuple) else out, *new


class Last(torch.nn.Module):
    def __init__(self, norm, head):
        super().__init__()
        self.norm, self.head = norm, head

    def forward(self, x):
        return self.head(self.norm(x))


def given(rotary, cfg, n):
    """Inputs for one token after n cached ones."""
    heads, width = cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    x = torch.randn(1, 1, cfg.hidden_size)
    return (x, *rotary(x, torch.tensor([[n]])), torch.randn(1, heads, n, width), torch.randn(1, heads, n, width))


def export_layer(layer, rotary, cfg, capacity):
    n = torch.export.Dim("n", min=2, max=capacity - 1)
    module = OneToken(layer)
    return module, torch.export.export(module, given(rotary, cfg, 7), dynamic_shapes=(None,) * 3 + ({2: n},) * 2).run_decompositions()


def weights(exported, module):
    """The parameters the export reads, in the order of its inputs."""
    state = dict(module.state_dict())
    return [state[s.target] for s in exported.graph_signature.input_specs if s.target]


def bits(t):
    return np.ascontiguousarray(t.detach().numpy(), np.float32).ravel().view(np.uint32).tolist()


class Llama:
    """What the scheduler asks of a model. Weights and the rotary table are inputs of the program."""
    def __init__(self, c, model):
        cfg, self.c = model.config, c
        self.layers = [export_layer(l, model.model.rotary_emb, cfg, c.positions) for l in model.model.layers]
        graphs = {str(e.graph) for _, e in self.layers}
        assert len(graphs) == 1, "the layers differ"
        self.graph = self.layers[0][1].graph
        self.last = Last(model.model.norm, model.lm_head)
        self.end = torch.export.export(self.last, (torch.randn(1, 1, cfg.hidden_size),)).run_decompositions()
        self.vocab, self.token_bits = cfg.vocab_size, (cfg.vocab_size - 1).bit_length()
        assert cfg.vocab_size == 2 ** self.token_bits, "a token is read bit by bit"
        self.kv_heads, self.head = cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
        entry = array(c.positions, array(self.kv_heads * self.head))
        self.hidden, self.cache = array(cfg.hidden_size), shape((entry, entry))
        own, end = ([array(w.numel()) for w in weights(e, m)] for m, e in (self.layers[0], (self.last, self.end)))
        table = model.model.embed_tokens.weight
        cos, sin = model.model.rotary_emb(table, torch.arange(c.positions)[None])
        self.own = shape(tuple(own))
        self.shared = shape((array(self.vocab, self.hidden), array(c.positions, (array(self.head), array(self.head))), tuple(end)))
        turns = [b for p in range(c.positions) for t in (cos, sin) for b in bits(t[0, p])]
        self.numbers = [*bits(table), *turns, *[b for w in weights(self.end, self.last) for b in bits(w)],
                        *[b for m, e in self.layers for w in weights(e, m) for b in bits(w)]]

    def embed(self, shared, token):
        return advance(shared[0], token, self.token_bits)[0]

    def layer(self, shared, own, x, position, count, entries):
        cos, sin = advance(shared[1], position, self.c.width)[0]
        turned = [expand(e.wires).reshape(-1, self.kv_heads, self.head).swapaxes(0, 1) for e in entries]
        run = Translator(self.graph, self.c.positions)
        x, *new = run.run([*(expand(a.wires) for a in (*own, x, cos, sin)), *turned], count)
        made = [Array(1, e.item, run.wires(k)) for k, e in zip(new, entries)]
        return run.one(x), tuple(concat(k, e[:-1]) for k, e in zip(made, entries))

    def sample(self, shared, x, zero, one):
        """The first token with the largest score. Its bits are then learned, so later steps can depend on them."""
        run = Translator(self.end.graph, 1)
        scores = run.one(run.run([*(expand(a.wires) for a in (*shared[2], x))], None)[0])

        def better(s, score):
            best, token, here, one = s
            wins, here = gate("flt", best, score), gate("add", here, one)
            return (gate("select", wins, score, best), gate("select", wins, here, token), here, one), ()
        (_, token, _, _), _ = scan(better, (scores[0], zero, zero, one), scores[1:])
        return learn_count(token, self.token_bits, zero)


def together(c, model):
    """The scheduler and the model. Its inputs and outputs are flat: the weights, then the scheduler's inputs."""
    w = shape(Weights(model.shared, array(c.layers, model.own)))
    parts = shape((w, *scheduler.inputs(c)))

    def main(flat):
        w, asked, arrived = unpack(parts, flat.wires)
        rings = scheduler.program(c, model)(asked, arrived, w)
        return Array(size(shape(rings)), 1, rings.wires)
    assert len(model.numbers) == size(w)
    return build(from_torch.FAMILY, main, array(size(parts)))


def layer(out, hidden=8, capacity=16):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=capacity, initializer_range=0.5)
    cfg._attn_implementation = "eager"
    rotary, head = LlamaRotaryEmbedding(cfg), hidden // 2
    module, exported = export_layer(LlamaDecoderLayer(cfg, 0).eval(), rotary, cfg, capacity)
    defs, data, count = from_torch.translate(exported, capacity)
    cases, far = [], 0.0
    for n in (2, 7, capacity - 1):
        x = given(rotary, cfg, n)
        exact = fixed_order.Fixed(exported).run(*weights(exported, module), *x)
        # The library's own kernels round in another order, so they agree only closely.
        far = max(far, float((exact[0] - module(*x)[0]).detach().abs().max() / exact[0].abs().max()))
        pad = lambda t: torch.cat([t.flip(2), torch.zeros(1, 1, capacity - n, head)], 2)
        numbers = [b for t in (*weights(exported, module), *x[:3], *map(pad, x[3:])) for b in bits(t)]
        assert len(numbers) + 1 == count
        cases.append({"inputs": numbers + [n], "unknown": len(numbers), "advice": "", "outputs": [b for t in exact for b in bits(t)]})
    print(f"{len(defs)} definitions, {len(data)} bytes. Largest relative difference from PyTorch's kernels {far:.1e}")
    return data, cases


def run(recorded, out):
    run = json.load(open(recorded))
    model = record.model(**record.SCENARIOS[run["scenario"]]).eval()
    model.config._attn_implementation = "eager"
    c = case.config(run)
    llama = Llama(c, model)
    defs = together(c, llama)
    print(f"{len(defs)} definitions, {len(llama.numbers)} weights")
    return write(from_torch.FAMILY, defs), llama.numbers


if __name__ == "__main__":
    kind, *args = sys.argv[1:]
    data, rest = {"layer": layer, "run": run}[kind](*args)
    open(args[-1] + ".bin", "wb").write(data)
    if kind == "layer":
        json.dump(rest, open(args[-1] + ".json", "w"))
    else:
        np.array(rest, "<u4").tofile(args[-1] + ".weights")
