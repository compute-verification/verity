"""vLLM's Llama for the scheduler to run. Its layer, last norm and projection are traced from the model vLLM loaded.

    llama.py RECORDED DIR    for a recorded run: DIR/tiny.bin and DIR/tiny.weights, the scheduler and the model together.
                             DIR/layer.bin and DIR/layer.json, one layer with its results at several cache lengths

Run it as `record.py` is run. `check.py` runs the files with `serving-model`. vLLM's kernels are those of
`fixed_order.py`. The embedding lookup and the choice of token are written here by hand.
"""
import json, sys
import numpy as np
import torch
import case, fixed_order, from_torch, record, scheduler
from frontend import Array, array, build, concat, gate, scan, shape, size, unpack, write
from from_torch import Translator, expand
from scheduler import Weights, advance, learn_count


class OneToken(torch.nn.Module):
    """vLLM's layer on one token. The cache is an input, newest first, and this token's entry is a result. vLLM adds the
    layer's two results when the next layer or the last norm begins. Here they are added at the end."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x, table, keys, values, position):
        attn, new = self.layer.self_attn, []

        def attention(*qkv):
            q, k, v = (t.view(-1, attn.head_dim) for t in qkv)
            new.extend((k, v))
            old = (torch.cat([n[:, None], c], 1) for n, c in zip((k, v), (keys, values)))
            return fixed_order.attend(q, *old, attn.scaling).view(1, -1)
        attn.attn.forward = attention
        attn.rotary_emb._match_cos_sin_cache_dtype = lambda _: table
        out, residual = self.layer(position, x, None)
        return out + residual, *new


class Last(torch.nn.Module):
    def __init__(self, norm, head):
        super().__init__()
        self.norm, self.head = norm, head

    def forward(self, x):
        return self.head.cpu_linear(self.norm(x), self.head.weight, None)


def given(model, n):
    """Inputs for one token after n cached ones."""
    attn = model.model.layers[0].self_attn
    cache = lambda: torch.randn(attn.num_kv_heads, n, attn.head_dim)
    return torch.randn(1, attn.hidden_size), attn.rotary_emb.cos_sin_cache.clone(), cache(), cache(), torch.tensor([n])


def export_layer(model, layer, capacity):
    n = torch.export.Dim("n", min=2, max=capacity - 1)
    return torch.export.export(OneToken(layer), given(model, 7), dynamic_shapes=(None, None, {1: n}, {1: n}, None)).run_decompositions()


def weights(exported):
    """The parameters the export reads, in the order of its inputs."""
    read = {m.name for m in exported.graph.nodes if m.op == "placeholder" and m.users}
    return [exported.state_dict[s.target] for s in exported.graph_signature.input_specs if s.target and s.arg.name in read]


def bits(t):
    return np.ascontiguousarray(t.detach().numpy(), np.float32).ravel().view(np.uint32).tolist()


class Llama:
    """What the scheduler asks of a model. Weights and the rotary table are inputs of the program."""
    def __init__(self, c, model):
        inner, self.c = model.model, c
        self.layers = [export_layer(model, l, c.positions) for l in inner.layers]
        assert len({str(e.graph) for e in self.layers}) == 1, "the layers differ"
        attn, hidden = inner.layers[0].self_attn, inner.layers[0].hidden_size
        self.end = torch.export.export(Last(inner.norm, model.lm_head), (torch.randn(1, hidden),)).run_decompositions()
        table, turns = inner.embed_tokens.weight, attn.rotary_emb.cos_sin_cache
        self.vocab, self.token_bits = len(table), (len(table) - 1).bit_length()
        assert self.vocab == 2 ** self.token_bits, "a token is read bit by bit"
        assert len(turns) == c.positions
        self.kv_heads, self.head = attn.num_kv_heads, attn.head_dim
        entry = array(c.positions, array(self.kv_heads * self.head))
        self.hidden, self.cache = array(hidden), shape((entry, entry))
        own, end = ([array(w.numel()) for w in weights(e)] for e in (self.layers[0], self.end))
        self.own = shape(tuple(own))
        self.shared = shape((array(self.vocab, self.hidden), array(turns.numel()), tuple(end)))
        self.numbers = [b for w in (table, turns, *weights(self.end), *(w for e in self.layers for w in weights(e))) for b in bits(w)]

    def embed(self, shared, token):
        return advance(shared[0], token, self.token_bits)[0]

    def layer(self, shared, own, x, position, count, entries):
        turned = [expand(e.wires).reshape(-1, self.kv_heads, self.head).swapaxes(0, 1) for e in entries]
        run = Translator(self.layers[0].graph, self.c.positions)
        x, *new = run.run([*(expand(a.wires) for a in (*own, x, shared[1])), *turned, expand(position)], count)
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


def layer_cases(model, capacity):
    torch.manual_seed(0)
    exported = export_layer(model, model.model.layers[0], capacity)
    defs, data, count = from_torch.translate(exported, capacity)
    print(f"one layer: {len(defs)} definitions, {len(data)} bytes")
    cases = []
    for n in (2, 7, capacity - 1):
        x, table, *cache, position = given(model, n)
        with fixed_order.InOrder():
            out = exported.module()(x, table, *cache, position)
        full = [torch.cat([t, torch.zeros(len(t), capacity - n, t.shape[2])], 1) for t in cache]
        numbers = [*(b for t in (*weights(exported), x, table, *full) for b in bits(t)), n, n]  # position, then cache length
        assert len(numbers) == count
        cases.append({"inputs": numbers, "unknown": len(numbers) - 2, "advice": "", "outputs": [b for t in out for b in bits(t)]})
    return data, cases


def main(recorded, folder):
    run = json.load(open(recorded))

    @torch.inference_mode(False)
    def write_all(model):
        for m in model.modules():  # ordinary parameters, which the exporter accepts
            for k, p in m._parameters.items():
                if p is not None:
                    m._parameters[k] = torch.nn.Parameter(p.data.clone(), requires_grad=False)
        c = case.config(run)
        llama = Llama(c, model)
        defs = together(c, llama)
        print(f"with the scheduler: {len(defs)} definitions, {len(llama.numbers)} weights")
        open(f"{folder}/tiny.bin", "wb").write(write(from_torch.FAMILY, defs))
        np.array(llama.numbers, "<u4").tofile(f"{folder}/tiny.weights")
        data, cases = layer_cases(model, c.positions)
        open(f"{folder}/layer.bin", "wb").write(data)
        json.dump(cases, open(f"{folder}/layer.json", "w"))
    record.engine(record.SCENARIOS[run["scenario"]]).apply_model(write_all)


if __name__ == "__main__":
    main(*sys.argv[1:])
