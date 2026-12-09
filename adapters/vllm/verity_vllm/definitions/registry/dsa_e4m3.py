"""[GLM-5.3] The DSA query steps that write e4m3 on the plain FP8 KV cache (`--kv-cache-dtype fp8`) on cc 10.x, vLLM d9105ea80
(the cache row itself is `dsa_ds_mla.DsaLatentRowFp8_v1`): `fused_q_cutedsl` (nvidia/ops/fused_q_cutedsl.py), which `fused_q`
runs on cc >= 10.0 when it quantizes the MQA query (kernels.py:876-930), in two parts:

- the MQA query, per head [e4m3(f32(ql_nope_i) * inv) | e4m3(r_j * inv)], inv = 1 / q_scale, r the f32 rotation of q_pe
  (:236-289);
- the indexer query, per head: the f32 rotation of its first 64 elements, amax = the `fmax` of 1e-4 and every |value|,
  scale = 2^ceil(log2(amax * f32(1/448))) by its exponent bits and inv = 1 / scale by its bits, e4m3(value * inv), and the
  head's weight (f32(w) * scale) * f32(softmax_scale * head_scale) (:291-420).

Every rotation is `dsa.rope_interleaved`'s: each element's own product fused, its partner's rounded (a product of two bf16 words
is exact in f32 but where it overflows or leaves f32's normal range).

Registered: `DsaMqaQCuteDslHead_v1{NOPE, R, SCALE}` (x: NOPE bf16, pe: R bf16, cs: R bf16) -> NOPE + R e4m3 and
`DsaMqaQCuteDsl_v1{NH, NOPE, R, SCALE}`, a token's NH heads; `DsaIndexerQCuteDslHead_v1{D, ROPE, NH}` (q: D bf16, cs: ROPE bf16, w:
bf16) -> (D e4m3, f32) and `DsaIndexerQCuteDsl_v1{H, D, ROPE}`, a token's H heads.  SCALE is the query's q_scale as served
(1.0 on GLM-5.3, which does not set it).
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.registry import dsa as D
from verity_vllm.definitions.registry.fp8 import E4M3
from verity_vllm.definitions.registry.prims import BF16, F32

#: f32(1/448), the nearest f32; 1e-4 as f32; the exponent bits' carry and mask; the bits of 2^254 / 2^e's exponent field
F_INV448, F_1EM4, MANT, EXP, INV_EXP = 0x3B124925, 0x38D1B717, 0x007FFFFF, 0x7F800000, 0x7F000000

_CONF = ("model-untested: read from the kernels' sources at the commits the module docstring pins; the B300 stand-in's Match "
         "capture is its hardware check")


def _row(n: int, words: list, t=E4M3) -> Coll:
    return Coll(Array(n, t), concat([w.refs for w in words]))


def check_mqa(NOPE: int, R: int, SCALE: float) -> None:
    if not (NOPE > 0 and R > 0 and R % 2 == 0 and SCALE > 0):
        raise ValueError(f"DsaMqaQCuteDsl: a NoPE width, an even rotary width and a positive q_scale (NOPE={NOPE}, R={R}, "
                         f"SCALE={SCALE})")


def _mqa_type(S, heads: bool):
    x, pe, out = Array(S.NOPE, BF16), Array(S.R, BF16), Array(S.NOPE + S.R, E4M3)
    if heads:
        x, pe, out = Array(S.NH, x), Array(S.NH, pe), Array(S.NH, out)
    return (("x", x), ("pe", pe), ("cs", Array(S.R, BF16))), out


@composite("DsaMqaQCuteDslHead", 1, ["NOPE", "R", "SCALE"], lambda S: _mqa_type(S, False), conformance=_CONF)
def DsaMqaQCuteDslHead(B, S, x, pe, cs):
    """One head of `fused_q_cutedsl`'s MQA query: inv = `F32Div`(1, SCALE); [`F32ToE4m3Sat`(`F32Mul`(f32(x_i), inv)) |
    `F32ToE4m3Sat`(`F32Mul`(r_j, inv))], r the f32 rotation of pe (`dsa.rope_interleaved`)."""
    check_mqa(S.NOPE, S.R, S.SCALE)
    o = D.word_ops(B)
    inv = o.div(o.word(D.f32_bits(1.0)), o.word(D.f32_bits(S.SCALE)))
    rot = D.rope_interleaved(o, [o.cvt(pe[j]) for j in range(S.R)], cs, S.R)
    return _row(S.NOPE + S.R, [o.e4m3(o.mul(v, inv)) for v in [o.cvt(x[i]) for i in range(S.NOPE)] + rot])


@composite("DsaMqaQCuteDsl", 1, ["NH", "NOPE", "R", "SCALE"], lambda S: _mqa_type(S, True), conformance=_CONF)
def DsaMqaQCuteDsl(B, S, x, pe, cs):
    """A token's NH heads of `fused_q_cutedsl`'s MQA query: head h `DsaMqaQCuteDslHead_v1` over x[h], pe[h] and the token's cs."""
    return B.batch(bind(DsaMqaQCuteDslHead, NOPE=S.NOPE, R=S.R, SCALE=S.SCALE), x, pe, cs, axes=(0, 0, None))


@composite("DsaIndexerQCuteDslHead", 1, ["D", "ROPE", "NH"],
           lambda S: ((("q", Array(S.D, BF16)), ("cs", Array(S.ROPE, BF16)), ("w", BF16)), Tuple(Array(S.D, E4M3), F32)),
           conformance=_CONF)
def DsaIndexerQCuteDslHead(B, S, q, cs, w):
    """One (token, head) of `fused_q_cutedsl`'s indexer query: x the f32 rotation of f32(q)'s first ROPE (`dsa.rope_interleaved`),
    amax = `F32Fmaxf` of 1e-4 and every `F32Fabs`(x_i), s = `F32Mul`(amax, f32(1/448)), e = (s + 0x7FFFFF) & 0x7F800000 as bits,
    inv = 0x7F000000 - e as bits; q = `F32ToE4m3Sat`(`F32Mul`(x_i, inv)) and the weight `F32Mul`(`F32Mul`(f32(w), e),
    f32(D^-0.5 NH^-0.5))."""
    D.check_row_statics(S.D, S.ROPE)
    o = D.word_ops(B)
    x = D.rope_interleaved(o, [o.cvt(q[i]) for i in range(S.D)], cs, S.ROPE)
    amax = o.fmaxf(o.word(F_1EM4), D.halving_tree([o.fabs(v) for v in x], o.fmaxf))
    e = o.iand(o.iadd(o.mul(amax, o.word(F_INV448)), o.word(MANT)), o.word(EXP))
    inv = o.isub(o.word(INV_EXP), e)
    weight = o.mul(o.mul(o.cvt(w), e), o.word(D.f32_bits(S.D ** -0.5 * S.NH ** -0.5)))
    return tuple_of(_row(S.D, [o.e4m3(o.mul(v, inv)) for v in x]), weight)


@composite("DsaIndexerQCuteDsl", 1, ["H", "D", "ROPE"],
           lambda S: ((("q", Array(S.H, Array(S.D, BF16))), ("cs", Array(S.ROPE, BF16)), ("w", Array(S.H, BF16))),
                      Tuple(Array(S.H, Array(S.D, E4M3)), Array(S.H, F32))),
           conformance=_CONF)
def DsaIndexerQCuteDsl(B, S, q, cs, w):
    """`fused_q_cutedsl`'s indexer outputs for one token (`index_q_fp8` [H, D], `index_weights_out` [H]): head h
    `DsaIndexerQCuteDslHead_v1{D, ROPE, NH=H}` over q[h] and w[h]."""
    return D.heads(B, bind(DsaIndexerQCuteDslHead, D=S.D, ROPE=S.ROPE, NH=S.H), S.H, S.D, q, cs, w)


DSA_E4M3_COMPOSITES = [DsaMqaQCuteDslHead, DsaMqaQCuteDsl, DsaIndexerQCuteDslHead, DsaIndexerQCuteDsl]
