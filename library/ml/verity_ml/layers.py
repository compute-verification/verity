"""Tensor operations. Weight shapes exclude any leading stack of repeated layers."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp


def rms(x, scale, eps):
    return x / jnp.sqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * scale


def rotary(x, tables):
    a, b = jnp.split(x, 2, -1)
    c, s = tables
    return jnp.concatenate((a * c - b * s, a * s + b * c), axis=-1)


def attention(q, k, v, mask=None):
    """Causal full-square reference. Head axis is second to last."""
    heads = q.shape[-2]
    k, v = (jnp.repeat(z, heads // z.shape[-2], axis=-2) for z in (k, v))
    logits = jnp.einsum("bthd,bshd->bhts", q, k) / q.shape[-1] ** 0.5
    if mask is None:
        i = jnp.arange(q.shape[1])
        mask = jnp.where(i[None, :] <= i[:, None], 0.0, -jnp.inf)
    probs = jnp.exp(jax.nn.log_softmax(logits + mask))
    return jnp.einsum("bhts,bshd->bthd", probs, v).reshape(*q.shape[:2], -1)


@dataclass(frozen=True)
class GQA:
    heads: int
    kv_heads: int
    rope: int

    def shapes(self, d):
        if self.heads * self.rope != d or self.heads % self.kv_heads:
            raise ValueError("incompatible head dimensions")
        return dict(q=(d, d), kv=(d, 2 * self.kv_heads * self.rope), out=(d, d))

    def __call__(self, p, x, tables):
        def heads(z):
            return z.reshape(*x.shape[:2], -1, self.rope)

        q = heads(x @ p["q"])
        k, v = map(heads, jnp.split(x @ p["kv"], 2, -1))
        return attention(rotary(q, tables), rotary(k, tables), v) @ p["out"]


def swiglu(gate, value):
    return (gate / (1.0 + jnp.exp(-gate))) * value


@dataclass(frozen=True)
class SwiGLU:
    width: int

    def shapes(self, d):
        return dict(up=(d, 2 * self.width), down=(self.width, d))

    def __call__(self, p, x):
        return swiglu(*jnp.split(x @ p["up"], 2, -1)) @ p["down"]


@dataclass(frozen=True)
class MLA:
    """Multi-head latent attention with decompressed training keys and values."""

    heads: int
    query_rank: int
    kv_rank: int
    plain: int
    rope: int
    value: int
    eps: float = 1e-6

    def shapes(self, d):
        return dict(
            q_down=(d, self.query_rank),
            norm_q=(self.query_rank,),
            q_up=(self.query_rank, self.heads * (self.plain + self.rope)),
            kv_down=(d, self.kv_rank + self.rope),
            norm_kv=(self.kv_rank,),
            kv_up=(self.kv_rank, self.heads * (self.plain + self.value)),
            out=(self.heads * self.value, d),
        )

    def __call__(self, p, x, tables):
        def split(z):
            return jnp.split(z.reshape(*x.shape[:2], self.heads, -1), (self.plain,), -1)

        q, qr = split(rms(x @ p["q_down"], p["norm_q"], self.eps) @ p["q_up"])
        latent, kr = jnp.split(x @ p["kv_down"], (self.kv_rank,), -1)
        k, v = split(rms(latent, p["norm_kv"], self.eps) @ p["kv_up"])
        kr = jnp.repeat(rotary(kr[:, :, None, :], tables), self.heads, axis=2)
        q = jnp.concatenate((q, rotary(qr, tables)), -1)
        return attention(q, jnp.concatenate((k, kr), -1), v) @ p["out"]


def lookup(table, ids):
    """Gather complete rows. Indices are in range, including repeats."""
    flat = table.reshape(table.shape[0], -1)
    rows = jax.lax.gather(
        flat,
        ids[..., None],
        jax.lax.GatherDimensionNumbers(
            offset_dims=(ids.ndim,), collapsed_slice_dims=(0,), start_index_map=(0,)
        ),
        (1, flat.shape[1]),
    )
    return rows.reshape(*ids.shape, *table.shape[1:])


def winners(scores, k):
    """Stable top-k for finite scores. Ties go to the first remaining index."""
    if not 1 <= k <= scores.shape[-1]:
        raise ValueError("invalid routing count")
    ids = []
    for _ in range(k):
        index = jnp.argmax(scores, -1)
        ids.append(index)
        scores = jnp.where(
            jnp.arange(scores.shape[-1]) == index[..., None], -jnp.inf, scores
        )
    return jnp.stack(ids, -1)


@dataclass(frozen=True)
class MoE:
    """One shared expert and group-limited routing, with fixed zero balancing bias."""

    width: int
    experts: int
    active: int
    groups: int
    selected_groups: int
    scale: float = 2.5
    exhaustive: bool = False

    def shapes(self, d):
        if (
            self.experts % self.groups
            or self.experts // self.groups < 2
            or self.active > self.selected_groups * self.experts // self.groups
        ):
            raise ValueError("incompatible expert groups")
        shared = SwiGLU(self.width).shapes(d)
        return dict(
            router=(d, self.experts),
            **shared,
            **{"routed_" + k: (self.experts, *s) for k, s in shared.items()},
        )

    def route(self, scores):
        grouped = scores.reshape(*scores.shape[:-1], self.groups, -1)
        top = winners(grouped, 2)
        pairs = jax.nn.one_hot(top, grouped.shape[-1]).sum(-2)
        groups = winners((pairs * grouped).sum(-1), self.selected_groups)
        keep = jax.nn.one_hot(groups, self.groups).sum(-2) > 0.0
        limited = jnp.where(keep[..., None], grouped, -jnp.inf).reshape(scores.shape)
        ids = winners(limited, self.active)
        weights = (jax.nn.one_hot(ids, self.experts) * scores[..., None, :]).sum(-1)
        return ids, self.scale * weights / weights.sum(-1, keepdims=True)

    def __call__(self, p, x):
        shared = SwiGLU(self.width)(p, x)
        ids, weights = self.route(1.0 / (1.0 + jnp.exp(-(x @ p["router"]))))
        if self.exhaustive:
            # Independent control: keep weights stationary, evaluate every expert.
            z = jnp.einsum("btd,edh->bteh", x, p["routed_up"])
            h = swiglu(*jnp.split(z, 2, -1))
            outputs = jnp.einsum("bteh,ehd->bted", h, p["routed_down"])
            mix = (jax.nn.one_hot(ids, self.experts) * weights[..., None]).sum(-2)
            return shared + (outputs * mix[..., None]).sum(-2)
        z = jnp.einsum("btd,btkdh->btkh", x, lookup(p["routed_up"], ids))
        h = swiglu(*jnp.split(z, 2, -1))
        routed = jnp.einsum("btkh,btkhd->btkd", h, lookup(p["routed_down"], ids))
        return shared + (routed * weights[..., None]).sum(-2)
