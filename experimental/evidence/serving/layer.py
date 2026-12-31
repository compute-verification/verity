"""Trace one layer of a small random Llama, and record what fixed-order arithmetic gives for several cache lengths.

Usage: layer.py OUT [HIDDEN CAPACITY], with torch and transformers. Writes OUT.bin and OUT.json for `serving-layer`.
This is Hugging Face's Llama layer. vLLM's has its own attention code.
"""
import json, sys
import numpy as np
import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
import fixed_order, from_torch


class OneToken(torch.nn.Module):
    """One new token beside a cache of earlier ones."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x, cos, sin, keys, values):
        class Cache:
            def update(self, k, v, *_, **__):
                return torch.cat([keys, k], 2), torch.cat([values, v], 2)
        out = self.layer(x, position_embeddings=(cos, sin), past_key_values=Cache(), attention_mask=None)
        return out[0] if isinstance(out, tuple) else out


def bits(t):
    return np.asarray(t.detach(), np.float32).ravel().view(np.uint32).tolist()


def main(out, hidden=8, capacity=16):
    hidden, capacity = int(hidden), int(capacity)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=capacity, initializer_range=0.5)
    cfg._attn_implementation = "eager"
    module, rotary, head = OneToken(LlamaDecoderLayer(cfg, 0).eval()), LlamaRotaryEmbedding(cfg), hidden // 2

    def inputs(n):
        x = torch.randn(1, 1, hidden)
        return (x, *rotary(x, torch.tensor([[n]])), torch.randn(1, 1, n, head), torch.randn(1, 1, n, head))
    n = torch.export.Dim("n", min=2, max=capacity - 1)
    exported = torch.export.export(module, inputs(7), dynamic_shapes=(None,) * 3 + ({2: n},) * 2).run_decompositions()
    defs, data, size = from_torch.translate(exported, capacity)
    weights = [exported.state_dict[s.target] for s in exported.graph_signature.input_specs if s.target]
    cases, far = [], 0.0
    for n in (2, 7, capacity - 1):
        given = inputs(n)
        exact, = fixed_order.Fixed(exported).run(*weights, *given)
        # The library's own kernels round in another order, so they agree only closely.
        far = max(far, float((exact - module(*given)).detach().abs().max() / exact.abs().max()))
        pad = lambda t: torch.cat([t.flip(2), torch.zeros(1, 1, capacity - n, head)], 2)
        x = [b for t in (*weights, *given[:3], *map(pad, given[3:])) for b in bits(t)] + [n]
        assert len(x) == size
        cases.append([x, bits(exact)])
    open(out + ".bin", "wb").write(data)
    json.dump(cases, open(out + ".json", "w"))
    print(f"{len(defs)} definitions, {len(data)} bytes. Largest relative difference from PyTorch's kernels {far:.1e}")


if __name__ == "__main__":
    main(*sys.argv[1:])
