"""Helpers shared by op rules: row iteration over leading axes, dtype and operand checks."""

from __future__ import annotations

import math

import numpy as np
import torch
from operations.attention.sparse_mla import scale_log2_bits
from verity.circuits.defs import FunctionDefinition
from verity.circuits.ops.fp32 import bits_of, f32_div_bits
from verity.circuits.ops.prims import const
from verity.circuits.refs import Coll, PartLog, array_of
from verity.circuits.types import Array

from verity_torch.frontend.outcomes import refuse
from verity_torch.frontend.strided_views import _tensor_type
from verity_torch.frontend.value_types import Alloc, shape_of


def kv_logs(ctx, layer_name: str, krow_list: list[Coll], vrow_list: list[Coll]) -> tuple[PartLog, PartLog]:
    """The key and value rows of `layer_name`'s history as `PartLog`s, one row per part, so that the rows an attention call
    reads are `log.cut(P)`. The logs follow the history lists: a row the cache write rebound starts a new log."""
    logs = ctx.state.setdefault("kv_logs", {})
    have = logs.get(layer_name) or (None, None)
    out = []
    for log, rows in zip(have, (krow_list, vrow_list)):
        if log is None or len(log) > len(rows) or any(p is not r.refs for p, r in zip(log.parts, rows)):
            log = PartLog()
        for r in rows[len(log):]:
            log.append(r.refs)
        out.append(log)
    logs[layer_name] = (out[0], out[1])
    return out[0], out[1]


#: `ctx.state` key of a pending cached prefix (`vllm_bindings.kv_prefix.KvPrefixRule`)
CACHED_PREFIX = "kv_prefix"


def refuse_cached_prefix(ctx, node, what: str) -> None:
    """Refuse an attention rule that does not read a cached prefix while one is pending."""
    if ctx.state.get(CACHED_PREFIX):
        refuse("numerics_unregistered", node, ctx.module_path(node), f"{what} does not read a cached prefix; only the dense "
                                                                     f"unified_attention_with_output rule does (KvPrefix[vllm])")


def norm_kind(ctx, role: str, node, N: int, eps: float, **statics) -> tuple[FunctionDefinition, tuple[Coll, ...]]:
    """The norm Definition for `role` (`rmsnorm`, `rmsnorm_fused`, `layer_norm`, `layer_norm_aten`; its other `statics`) and its trailing
    operands: `EPS` a static where the vocabulary has the role, else `{role}_value`'s epsilon operand, the f32 word the kernel reads:
    a constant, or under `registered_values` the registered value `eps`, the same name the fold supplies."""
    if ctx.registered_values:
        return ctx.kind(f"{role}_value", node, N=N, **statics), (ctx.supplied("eps", 32, bits_of(eps), node),)
    if ctx.vocab.has(role):
        return ctx.kind(role, node, N=N, EPS=eps, **statics), ()
    return ctx.kind(f"{role}_value", node, N=N, **statics), (ctx.call(const(32, bits_of(eps)), node=node),)


def scalar_kind(ctx, role: str, node, N: int, C: float) -> tuple[FunctionDefinition, tuple[Coll, ...]]:
    """The elementwise kind `role` (`bf16_div_scalar`, `bf16_mul_scalar`, `add_scalar_f32`, `add_scalar_bf16`) and its trailing operands:
    `C` a static, or under `registered_values` the f32 word the ATen kernel reads (the division's `RN32(1 / C)`, else `f32(C)`), a
    registered value of its own named by the role (`div_scalar`, `mul_scalar`, `add_scalar_f32`, `add_scalar_bf16`; `_1`, ... for
    another value)."""
    if not ctx.registered_values:
        return ctx.kind(role, node, N=N, C=C), ()
    bits = f32_div_bits(0x3F800000, bits_of(C)) if role == "bf16_div_scalar" else bits_of(C)
    return ctx.kind(f"{role}_value", node, N=N), (ctx.supplied(role.removeprefix("bf16_"), 32, bits, node, distinct=True),)


def attention_scale(ctx, D: int, node, cap: float | None = None) -> tuple[Coll, ...]:
    """The attention chain's trailing operands: none (the scale `D^-0.5 * log2(e)` a constant), or under `registered_values` the
    registered value `scale_log2_d{D}`, the same name the fold supplies; a softcapped chain's (`cap`) are FA2's two words instead,
    `softcap_mul_d{D}` (`softmax_scale / cap`) and `softcap_scale_log2` (`cap * log2(e)`)."""
    if not ctx.registered_values:
        return ()
    if cap is not None:
        scale, cap32 = np.float32(D ** -0.5), np.float32(cap)
        return (ctx.supplied(f"softcap_mul_d{D}", 32, bits_of(scale / cap32), node),
                ctx.supplied("softcap_scale_log2", 32, bits_of(np.float32(float(cap32) * 1.4426950408889634)), node))
    return (ctx.supplied(f"scale_log2_d{D}", 32, scale_log2_bits(D ** -0.5), node),)


def rows_of(x: Coll) -> tuple[list[Coll], tuple[int, ...]]:
    """`x[..., K]` as its rows `[K]` in row-major order, plus the leading shape."""
    shape, w = shape_of(x.type)
    if not shape:
        raise ValueError("a scalar has no rows")
    K = shape[-1]
    lead = tuple(shape[:-1])
    n = math.prod(lead) if lead else 1
    flat = x.reshape(Array(n, Array(K, x.type if not isinstance(x.type, Array) else _leaf(x.type))))
    return [flat[i] for i in range(n)], lead


def _leaf(t):
    while isinstance(t, Array):
        t = t.elem
    return t


def from_rows(rows: list[Coll], lead: tuple[int, ...]) -> Coll:
    """Reassemble rows `[N]` into `[*lead, N]`."""
    if not rows:
        raise ValueError("no rows")
    out = array_of(rows)
    N = rows[0].type.n if isinstance(rows[0].type, Array) else 1
    w = shape_of(rows[0].type)[1]
    return out.reshape(_tensor_type(tuple(lead) + (N,), w)) if lead else rows[0]


def dtype_is(ctx, a, *dts: torch.dtype) -> bool:
    dt = ctx.dtype_of(a) if isinstance(a, torch.fx.Node) else None
    return dt in dts


def shape(ctx, a) -> tuple[int, ...] | None:
    return ctx.shape_of_node(a) if isinstance(a, torch.fx.Node) else None


def known(s: tuple[int, ...] | None) -> tuple[int, ...]:
    """`shape`'s answer for an operand its rule has matched as a tensor: a TypeError where there is none, as indexing or
    unpacking the absent shape was."""
    if s is None:
        raise TypeError("the operand has no static shape")
    return s


def row_value(ctx, a, name: str, dtype: torch.dtype = torch.bfloat16) -> str | None:
    """Why operand `a` (`name` in the refusal) is not a value collection of `dtype` with rank >= 1, or None if it is or
    is an allocation, which a rule may write."""
    if not isinstance(a, torch.fx.Node):
        return f"{name} is not a graph value"
    v = ctx.val(a)
    if isinstance(v, Alloc):
        return None
    if not isinstance(v, Coll):
        return f"{name} is not a value collection ({type(v).__name__})"
    if not dtype_is(ctx, a, dtype):
        return f"numerics_unregistered: {name} has dtype {ctx.dtype_of(a)}; the profile's kinds are {dtype}"
    if not shape(ctx, a):
        return f"{name} is a scalar"
    return None


def and_mul_operands(node, ctx):
    """An `act_and_mul` kernel's `(out!, x[.., 2I])`: x a bf16 row value, out an allocation (or value) of [.., I]."""
    out, x = node.args[:2]
    r = row_value(ctx, x, "x")
    if r:
        return r
    if not isinstance(ctx.val(out), (Alloc, Coll)):
        return "out is not an allocation/value"
    xs, os_ = known(shape(ctx, x)), shape(ctx, out)
    if xs[-1] % 2 or os_ != xs[:-1] + (xs[-1] // 2,):
        return f"out {os_} vs x {xs}"
    return True


def call_args(node) -> dict:
    """The call's arguments by their schema names, with the defaults the export leaves out of a call that passes them."""
    names = node.target._schema.arguments
    return {**{x.name: x.default_value for x in names if x.has_default_value()}, **dict(zip((x.name for x in names), node.args)),
            **node.kwargs}


__all__ = ["rows_of", "from_rows", "dtype_is", "shape", "known", "call_args", "norm_kind"]
