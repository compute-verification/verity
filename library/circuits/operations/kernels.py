"""The word Definitions' kernels: an operation's numpy reference registered with `verity.circuits.evaluation` under the
Definition's id, as kernel "rows". A kernel takes each parameter's words with a leading batch axis and the statics by name,
and returns every instance's output words; a Definition with none here is evaluated by its gates."""
from __future__ import annotations

from typing import Callable

import numpy as np
from verity.circuits.evaluation import register_kernel
from verity.circuits.evaluation.reference import key_of

from operations.activation.gated_reference import gated_activation
from operations.embedding_reference import embedding
from operations.moe.combine_reference import expert_combine
from operations.moe.router_reference import expert_router
from operations.pointwise_reference import pointwise
from operations.position.rope_reference import rotary_embedding
from operations.sample.argmax_reference import argmax

__all__ = ["KERNEL", "instance"]

KERNEL = "rows"
_KERNELS: dict[str, Callable] = {}


def _kernel(*ids: str):
    def register(fn: Callable) -> Callable:
        for fid in ids:
            _KERNELS[fid] = fn
            register_kernel(fid, lambda *arrays, _fn=fn, **statics: (_flat(_fn(*arrays, **statics)), None), kernel=KERNEL,
                            domain="every encoding")
        return fn
    return register


def _flat(out) -> np.ndarray:
    parts = out if isinstance(out, tuple) else (out,)
    return np.concatenate([np.asarray(p).reshape(len(p), -1).astype(np.uint64) for p in parts], axis=1)


def instance(target, kernel: str = KERNEL) -> Callable:
    """``target``'s kernel on one instance: ``fn(*words, **statics)`` -> its output words."""
    if kernel != KERNEL:
        raise KeyError(f"no kernel {kernel!r} for {key_of(target)}")
    fn = _KERNELS[key_of(target)]
    return lambda *words, **statics: _flat(fn(*(np.asarray(w)[None] for w in words), **statics))[0]


@_kernel("Embedding_v1")
def _embedding(token, table, *, V, H):
    return embedding(token.reshape(-1), table.reshape(-1, V, H))


@_kernel("MoeSum_v1")
def _sum(y, *, TOPK, H):
    return expert_combine(y.reshape(-1, TOPK, H), routine="vllm")


@_kernel("SiluMul_v1")
def _silu(gu, *, I):
    return gated_activation("silu", "correctly_rounded", gu[:, :I], gu[:, I:])


@_kernel("SiluMul_v2")
def _silu_expf(gu, *, I):
    return gated_activation("silu", "cuda_expf", gu[:, :I], gu[:, I:])


@_kernel("BiasAdd_v1", "ResidualAdd_v1")
def _add(x, y, *, N):
    return pointwise("add", "vector", "bf16", x, y)


@_kernel("Bf16MulScalarTensor_v1")
def _scale(x, s, *, N):
    return pointwise("multiply", "scalar", "bf16", x, s)


@_kernel("RoPE_v1")
def _rope(x, cos_sin, *, NHEADS, D):
    return rotary_embedding(x.reshape(-1, NHEADS, D), cos_sin, pairing="halves", routine="vllm")


@_kernel("MoeRouterTopK_v1")
def _router(logits, *, E, TOPK, VPT):
    return expert_router(logits, experts=E, k=TOPK, score="softmax", renormalize=False, scale=None, routine="vllm", values_per_thread=VPT)


@_kernel("MoeRouterTopKNorm_v1")
def _router_norm(logits, *, E, TOPK, VPT):
    return expert_router(logits, experts=E, k=TOPK, score="softmax", renormalize=True, scale=None, routine="vllm", values_per_thread=VPT)


@_kernel("TokenSelect_v1")
def _token(logits, *, V):
    return argmax(logits, "bf16", "skipped").astype(np.uint32)
