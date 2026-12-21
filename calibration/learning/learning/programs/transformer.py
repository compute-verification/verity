"""Causal byte prediction with tied input and output embeddings."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(),
            nn.Linear(4 * width, width, bias=False),
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            u.reshape(b, t, self.heads, -1).transpose(1, 2)
            for u in self.qkv(self.attn_norm(x)).chunk(3, dim=-1)
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ff_norm(x))


class Decoder(nn.Module):
    def __init__(self, d, layers, length):
        super().__init__()
        self.vocab = nn.Embedding(256, d)
        nn.init.normal_(self.vocab.weight, std=0.02)
        self.pos = nn.Parameter(torch.randn(length, d) * 0.02)
        self.blocks = nn.Sequential(*(Block(d, max(1, d // 64)) for _ in range(layers)))
        self.norm = nn.LayerNorm(d)

    def forward(self, rows):
        z = self.blocks(self.vocab(rows[:, :-1]) + self.pos)
        logits = F.linear(self.norm(z), self.vocab.weight)
        return F.cross_entropy(logits.float().flatten(0, 1), rows[:, 1:].flatten())
