"""Kind vocabularies: the registered definitions a derivation mode binds semantic roles to (GUIDANCE §43.2).

A rule never names a kind directly; it asks `ctx.kind(role, **statics)`. The vocabulary of the (mode, profile)
answers with a bound registered definition or `None` (-> `Unsupported(numerics_unregistered)`). Provenance records
the vocabulary's name and version, so "which kernels does this program claim" is pinned per derivation.

`Vocabulary` is one vocabulary and `REFERENCE_CPU_F32` reference mode's; a caller passes any other mode's to `derive`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

from operations import reference as RF
from verity.circuits.defs import bind as ir_bind

from verity_torch.frontend.rules import ref_kinds as R
from verity_torch.frontend.rules import words as W

@dataclass
class Vocabulary:
    name: str
    mode: str
    profile: str | None
    kinds: dict[str, Callable[..., object]] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def version(self) -> str:
        rows = []
        for role in sorted(self.kinds):
            rows.append(f"{role}:{self.notes.get(role, '')}")
        return hashlib.sha256("\n".join([self.name, self.notes.get("_pin", "")] + rows).encode()).hexdigest()[:16]

    def kind(self, role: str, **statics):
        binder = self.kinds.get(role)
        if binder is None:
            return None
        try:
            return binder(**statics)
        except TypeError:
            return None

    def has(self, role: str) -> bool:
        return role in self.kinds

    def to_json(self) -> dict:
        d = {"name": self.name, "version": self.version, "mode": self.mode, "profile": self.profile,
             "roles": {r: self.notes.get(r, "") for r in sorted(self.kinds)}}
        pin = self.notes.get("_pin")
        if pin is not None:
            d["pin"] = pin
        return d


def _pointwise(operation: str):
    return lambda N, DT: ir_bind(RF.ReferencePointwise, width=N, format=DT, operation=operation)


#: the attention score's scale by the role's ``SCALE_OP``
_SCALE = {"mul": "multiply", "div": "divide"}

REFERENCE_CPU_F32 = Vocabulary(
    "reference", "reference", None,
    kinds={
        "linear": lambda K, N, DT, BIAS: ir_bind(RF.ReferenceLinear, depth=K, width=N, format=DT, bias=bool(BIAS)),
        "add": _pointwise("add"),
        "mul": _pointwise("multiply"),
        "relu": _pointwise("relu"),
        "silu": _pointwise("silu"),
        "gelu": lambda N, DT, APPROX: _pointwise(f"gelu_{APPROX}")(N, DT),
        "layer_norm_value": lambda N, DT: ir_bind(RF.ReferenceLayerNorm, width=N, format=DT),
        "rmsnorm_value": lambda N, DT: ir_bind(RF.ReferenceRmsNorm, width=N, format=DT),
        "softmax": lambda N, DT: ir_bind(RF.ReferenceSoftmax, width=N, format=DT),
        "embedding": lambda V, H, DT: ir_bind(RF.ReferenceEmbedding, rows=V, width=H, format=DT),
        "argmax": lambda V, DT: ir_bind(RF.ReferenceArgmax, width=V, format=DT),
        "i64_to_i32": lambda: W.I64ToI32,
        "eager_attention": lambda T, NH, KVH, D, DT, SCALE_OP: ir_bind(
            RF.ReferenceAttention, keys=T, heads=NH, kv_heads=KVH, width=D, format=DT, scale=_SCALE[SCALE_OP]),
        "rope_heads": lambda NHEADS, D, DT: ir_bind(RF.ReferenceRotaryEmbedding, heads=NHEADS, width=D, format=DT),
        "bf16_to_f32": lambda N: ir_bind(R.DeriveRefBf16ToF32, N=N),
        "f32_to_bf16": lambda N: ir_bind(R.DeriveRefF32ToBf16Rn, N=N),
    },
    notes={
        "linear": "ReferenceLinear_v1{depth,width,format,bias}",
        "add": "ReferencePointwise_v1{width,format,operation=add}",
        "mul": "ReferencePointwise_v1{width,format,operation=multiply}",
        "relu": "ReferencePointwise_v1{width,format,operation=relu}",
        "silu": "ReferencePointwise_v1{width,format,operation=silu}",
        "gelu": "ReferencePointwise_v1{width,format,operation=gelu_tanh}",
        "layer_norm_value": "ReferenceLayerNorm_v1{width,format}(x, weight, bias, epsilon)",
        "rmsnorm_value": "ReferenceRmsNorm_v1{width,format}(x, weight, epsilon)",
        "softmax": "ReferenceSoftmax_v1{width,format}",
        "embedding": "ReferenceEmbedding_v1{rows,width,format}",
        "argmax": "ReferenceArgmax_v1{width,format}",
        "i64_to_i32": W.I64ToI32.id,
        "eager_attention": "ReferenceAttention_v1{keys,heads,kv_heads,width,format,scale}",
        "rope_heads": "ReferenceRotaryEmbedding_v1{heads,width,format}",
        "bf16_to_f32": "batched Bf16ToF32_v1 (exact widening; derive-lane composite over the registered primitive)",
        "f32_to_bf16": "batched F32ToBf16Rn_v1 (RNE narrowing; derive-lane composite over the registered primitive)",
    })


def vocabulary_for(mode: str, profile: str | None) -> Vocabulary:
    """Reference mode's vocabulary; any other mode's is its caller's, passed to `derive` as `vocabulary`."""
    if mode == "reference":
        return REFERENCE_CPU_F32
    raise ValueError(f"mode {mode!r} (profile {profile!r}) has no vocabulary here: pass derive's `vocabulary`")


__all__ = ["Vocabulary", "REFERENCE_CPU_F32", "vocabulary_for"]
