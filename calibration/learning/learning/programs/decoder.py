"""Byte decoders. Parameter paths double as names in the training circuit."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import nn


def rotate(x):
    a, b = jnp.split(x, 2, -1)
    phase = jnp.arange(x.shape[1])[:, None] * 10000.0 ** (
        -jnp.arange(a.shape[-1]) / a.shape[-1]
    )
    c, s = jnp.cos(phase)[:, None], jnp.sin(phase)[:, None]
    return jnp.concatenate((a * c - b * s, b * c + a * s), -1)


def attention(qkv, heads, groups, rope, mask):
    b, t, _ = qkv.shape
    d = qkv.shape[-1] // (heads + 2 * groups)
    q, k, v = jnp.split(qkv.reshape(b, t, -1, d), (heads, heads + groups), axis=2)
    if rope:
        q, k = rotate(q), rotate(k)
    k, v = (jnp.repeat(x, heads // groups, 2) for x in (k, v))
    logits = jnp.einsum("bthd,bshd->bhts", q, k) / d**0.5
    weights = (
        jnp.exp(nn.log_softmax(logits + mask))
        if mask is not None
        else nn.softmax(jnp.where(jnp.tri(t, dtype=bool), logits, -jnp.inf), -1)
    )
    return jnp.einsum("bhts,bshd->bthd", weights, v).reshape(b, t, -1)


def experts(x, router, up, down):
    prob = nn.softmax(x @ router)
    idx = jnp.argmax(prob, -1)
    h = nn.gelu(jnp.einsum("btd,btdh->bth", x, up[idx]), approximate=False)
    return jnp.einsum("bth,bthd->btd", h, down[idx]) * prob.max(-1, keepdims=True)


def recurrent(x, wx, wh, bx, bh):
    def cell(h, token):
        r, z, n = jnp.split(token @ wx + bx, 3, -1)
        a, b, c = jnp.split(h @ wh + bh, 3, -1)
        gate = nn.sigmoid(z + b)
        h = gate * h + (1 - gate) * jnp.tanh(n + nn.sigmoid(r + a) * c)
        return h, h

    _, states = jax.lax.scan(cell, jnp.zeros_like(x[:, 0]), x.swapaxes(0, 1))
    return states.swapaxes(0, 1)


@dataclass(frozen=True)
class Decoder:
    width: int
    depth: int
    context: int
    architecture: str = "dense"

    def heads(self):
        heads = {"gqa": 4, "experts": 2}.get(
            self.architecture, max(1, self.width // 64)
        )
        return heads, 2 if self.architecture == "gqa" else heads

    def init(self, seed):
        rng = np.random.default_rng(seed)
        d = self.width
        heads, kv = self.heads()
        if d % heads or (self.architecture == "gqa" and d % 8):
            raise ValueError("incompatible attention width")

        def matrix(m, n, *prefix):
            return rng.standard_normal((*prefix, m, n), dtype=np.float32) / m**0.5

        p = {"vocab": rng.standard_normal((256, d), dtype=np.float32) * 0.02}
        if self.architecture in ("dense", "experts"):
            p["pos"] = rng.standard_normal((self.context, d), dtype=np.float32) * 0.02

        def norm(name):
            p[name + ".weight"] = np.ones(d, np.float32)
            if self.architecture != "gqa":
                p[name + ".bias"] = np.zeros(d, np.float32)

        norm("norm")
        for i in range(self.depth):
            k = f"blocks.{i}."
            if self.architecture == "gru":
                for side in ("x", "h"):
                    p[k + "w" + side] = matrix(d, 3 * d)
                    p[k + "b" + side] = np.zeros(3 * d, np.float32)
                continue
            norm(k + "attn_norm")
            norm(k + "ff_norm")
            p[k + "qkv"] = matrix(d, d + 2 * kv * (d // heads))
            p[k + "out"] = matrix(d, d)
            if self.architecture == "experts":
                p[k + "router"] = matrix(d, 4)
                p[k + "up"] = matrix(d, 4 * d, 4)
                p[k + "down"] = matrix(4 * d, d, 4)
            elif self.architecture == "gqa":
                p[k + "up"] = matrix(d, 6 * d)
                p[k + "down"] = matrix(3 * d, d)
            else:
                p[k + "up"] = matrix(d, 4 * d)
                p[k + "down"] = matrix(4 * d, d)
        return jax.tree.map(jnp.asarray, p)

    def __call__(self, p, tokens, *, mask=None):
        """With a mask the reference recipe takes one-hot tokens and additive attention bias."""
        reference = mask is not None

        def linear(x, key):
            if key + ".gain" in p:
                x = x * p[key + ".gain"]
            y = x @ p[key]
            if key + ".a" in p:
                y = y + (x @ p[key + ".a"]) @ p[key + ".b"]
            return y

        def norm(x, key):
            if key + ".bias" in p:
                x = x - x.mean(-1, keepdims=True)
            variance = jnp.mean(x * x, -1, keepdims=True) + 1e-5
            x = x / jnp.sqrt(variance) if reference else x * jax.lax.rsqrt(variance)
            return x * p[key + ".weight"] + p.get(key + ".bias", 0.0)

        x = tokens @ p["vocab"] if reference else p["vocab"][tokens]
        if "pos" in p:
            x = x + (
                p["pos"]
                if tokens.shape[1] == self.context
                else p["pos"][: tokens.shape[1]]
            )
        for i in range(self.depth):
            k = f"blocks.{i}."
            if self.architecture == "gru":
                x = x + recurrent(x, *(p[k + a] for a in ("wx", "wh", "bx", "bh")))
                continue
            qkv = linear(norm(x, k + "attn_norm"), k + "qkv")
            x = x + linear(
                attention(qkv, *self.heads(), self.architecture == "gqa", mask),
                k + "out",
            )
            h = norm(x, k + "ff_norm")
            if self.architecture == "experts":
                x = x + experts(h, p[k + "router"], p[k + "up"], p[k + "down"])
                continue
            h = linear(h, k + "up")
            if self.architecture == "gqa":
                a, b = jnp.split(h, 2, -1)
                h = nn.silu(a) * b
            else:
                h = nn.gelu(h, approximate=reference)
            x = x + linear(h, k + "down")
        return norm(x, "norm") @ p["vocab"].T
