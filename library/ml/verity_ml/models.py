"""One pre-norm decoder. Each stage has independent weights and one scan body."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .layers import GQA, MLA, MoE, SwiGLU, lookup, rms


@dataclass(frozen=True)
class Transformer:
    width: int
    vocab: int
    attention: GQA | MLA
    stages: tuple[tuple[int, SwiGLU | MoE], ...]
    eps: float = 1e-5
    theta: float = 500000.0

    def parameters(self):
        d = self.width

        def array(*shape):
            return jax.ShapeDtypeStruct(shape, jnp.float32)

        def stack(n, ff):
            def blocks(module):
                return {k: array(n, *s) for k, s in module.shapes(d).items()}

            return dict(
                attn=blocks(self.attention),
                ff=blocks(ff),
                norm1=array(n, d),
                norm2=array(n, d),
            )

        return dict(
            embed=array(self.vocab, d),
            norm=array(d),
            head=array(d, self.vocab),
            stages=tuple(stack(n, ff) for n, ff in self.stages),
        )

    def init(self, seed=0):
        """Small executable examples only. Large recipes use parameters() directly."""
        rng = np.random.default_rng(seed)

        def weight(path, x):
            if path[-1].key.startswith("norm"):
                return jnp.ones(x.shape)
            return jnp.asarray(
                rng.standard_normal(x.shape, dtype=np.float32) / x.shape[-2] ** 0.5
            )

        return jax.tree_util.tree_map_with_path(weight, self.parameters())

    def positions(self, length):
        half = self.attention.rope // 2
        phase = jnp.arange(length)[:, None, None] * self.theta ** (
            -jnp.arange(half) / half
        )
        return jnp.cos(phase), jnp.sin(phase)

    def __call__(self, p, tables, tokens):
        x = lookup(p["embed"], tokens)
        for (_, ff), weights in zip(self.stages, p["stages"], strict=True):

            def layer(x, w):
                x = x + self.attention(w["attn"], rms(x, w["norm1"], self.eps), tables)
                return x + ff(w["ff"], rms(x, w["norm2"], self.eps)), None

            x, _ = jax.lax.scan(layer, x, weights)
        return rms(x, p["norm"], self.eps) @ p["head"]
