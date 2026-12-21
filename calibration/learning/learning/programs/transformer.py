"""Causal byte prediction with tied input and output embeddings."""

import torch
from torch import nn
from torch.nn import functional as F

from .layers import gelu, rotary


class Block(nn.Module):
    def __init__(
        self, width, heads, *, kv_heads=None, norm=nn.LayerNorm, ff=gelu, rope=False
    ):
        super().__init__()
        self.heads = heads
        self.kv_heads = heads if kv_heads is None else kv_heads
        self.rope = rope
        if (
            heads <= 0
            or self.kv_heads <= 0
            or width % heads
            or heads % self.kv_heads
            or (rope and (width // heads) % 2)
        ):
            raise ValueError("incompatible head dimensions")
        self.kv_width = width // heads * self.kv_heads
        self.attn_norm = norm(width)
        self.qkv = nn.Linear(width, width + 2 * self.kv_width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = norm(width)
        self.ff = ff(width)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.attn_norm(x))
        q, k, v = (
            u.reshape(b, t, -1, d // self.heads).transpose(1, 2)
            for u in qkv.split((d, self.kv_width, self.kv_width), dim=-1)
        )
        if self.rope:
            q, k = rotary(q), rotary(k)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=self.heads != self.kv_heads
        )
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ff_norm(x))


class Decoder(nn.Module):
    def __init__(
        self, d, layers, length, *, block=None, norm=nn.LayerNorm, positions=True
    ):
        super().__init__()
        self.vocab = nn.Embedding(256, d)
        nn.init.normal_(self.vocab.weight, std=0.02)
        self.pos = nn.Parameter(torch.randn(length, d) * 0.02) if positions else None
        if block is None:

            def block(width):
                return Block(width, max(1, width // 64), norm=norm)

        self.blocks = nn.Sequential(*(block(d) for _ in range(layers)))
        self.norm = norm(d)

    def logits(self, tokens):
        x = self.vocab(tokens)
        if self.pos is not None:
            pos = (
                self.pos
                if tokens.size(1) == len(self.pos)
                else self.pos[: tokens.size(1)]
            )
            x = x + pos
        return F.linear(self.norm(self.blocks(x)), self.vocab.weight)

    def forward(self, rows):
        logits = self.logits(rows[:, :-1])
        return F.cross_entropy(logits.float().flatten(0, 1), rows[:, 1:].flatten())
