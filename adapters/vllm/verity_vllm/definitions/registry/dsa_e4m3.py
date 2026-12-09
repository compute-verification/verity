"""[GLM-5.3] The DSA steps that write e4m3 on the plain FP8 KV cache (`--kv-cache-dtype fp8`) on cc 10.x, vLLM d9105ea80:

1. `_fused_norm_rope_kernel` program 1 under ``MLA_CACHE_FP8`` (models/deepseek_v32/common/kernels.py:210-312): kv_c_out and
   k_pe_out as `dsa_ds_mla`'s row writes them, and the 576-byte cache entry [e4m3(y_i / s) | e4m3(r_j / s)], y the norm's f32
   output before its bf16 rounding (`dsa_ds_mla`'s y), r the f32 rotation of k_pe before its bf16 rounding, s the layer's
   k_scale (``mla_cache_scale_ptr``); ``/`` is Triton's `div.full.f32` (`dsa_ds_mla`'s tiles) and the cast
   `cvt.rn.satfinite.e4m3x2.f32`.
2. `fused_q_cutedsl` (nvidia/ops/fused_q_cutedsl.py), which `fused_q` runs on cc >= 10.0 when it quantizes the MQA query
   (kernels.py:876-930), in two parts:
   - the MQA query, per head [e4m3(f32(ql_nope_i) * inv) | e4m3(r_j * inv)], inv = 1 / q_scale, r the f32 rotation of q_pe
     (:236-289);
   - the indexer query, per head: the f32 rotation of its first 64 elements, amax = the `fmax` of 1e-4 and every |value|,
     scale = 2^ceil(log2(amax * f32(1/448))) by its exponent bits and inv = 1 / scale by its bits, e4m3(value * inv), and the
     head's weight (f32(w) * scale) * f32(softmax_scale * head_scale) (:291-420).

Every rotation is `dsa.rope_interleaved`'s: each element's own product fused, its partner's rounded (a product of two bf16 words
is exact in f32 but where it overflows or leaves f32's normal range).

Registered: `DsaLatentRowE4m3_v1{KVL, R, EPS, SCALE}` (kv: KVL + R bf16, w: KVL bf16, cs: R bf16) -> (latent: KVL + R bf16, cache:
KVL + R e4m3); `DsaMqaQCuteDslHead_v1{NOPE, R, SCALE}` (x: NOPE bf16, pe: R bf16, cs: R bf16) -> NOPE + R e4m3 and
`DsaMqaQCuteDsl_v1{NH, NOPE, R, SCALE}`, a token's NH heads; `DsaIndexerQCuteDslHead_v1{D, ROPE, NH}` (q: D bf16, cs: ROPE bf16, w:
bf16) -> (D e4m3, f32) and `DsaIndexerQCuteDsl_v1{H, D, ROPE}`, a token's H heads.  SCALE is the cache's k_scale or the query's
q_scale as served (1.0 on GLM-5.3, which sets neither).
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.registry import dsa as D
from verity_vllm.definitions.registry import dsa_norm as DN
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry.boolean_rope import RoPEHeadGptJV2
from verity_vllm.definitions.registry.fp8 import E4M3
from verity_vllm.definitions.registry.prims import BF16, F32

#: f32(1/448), the nearest f32; 1e-4 as f32; the exponent bits' carry and mask; the bits of 2^254 / 2^e's exponent field
F_INV448, F_1EM4, MANT, EXP, INV_EXP = 0x3B124925, 0x38D1B717, 0x007FFFFF, 0x7F800000, 0x7F000000

_CONF = ("model-untested: read from the kernels' sources at the commits the module docstring pins; the B300 stand-in's Match "
         "capture is its hardware check")


def _row(n: int, words: list, t=E4M3) -> Coll:
    return Coll(Array(n, t), concat([w.refs for w in words]))


def _scaled(o: D.Ops, SCALE: float):
    """x / SCALE as Triton's `div.full.f32`: `DivFullScaleA(x, s)` times `DivFullRcp(s)`, the reciprocal once."""
    s = o.word(D.f32_bits(SCALE))
    rcp = o.rcp(s)
    return lambda x: o.mul(o.scale_a(x, s), rcp)


def check_row(KVL: int, R: int, EPS: float, SCALE: float) -> None:
    DN.check_statics(KVL, EPS)
    if not (R > 0 and R % 2 == 0 and SCALE > 0):
        raise ValueError(f"DsaLatentRowE4m3: an even rotary width and a positive cache scale (R={R}, SCALE={SCALE})")


@composite("DsaLatentRowE4m3", 1, ["KVL", "R", "EPS", "SCALE"],
           lambda S: ((("kv", Array(S.KVL + S.R, BF16)), ("w", Array(S.KVL, BF16)), ("cs", Array(S.R, BF16))),
                      Tuple(Array(S.KVL + S.R, BF16), Array(S.KVL + S.R, E4M3))),
           conformance=_CONF)
def DsaLatentRowE4m3(B, S, kv, w, cs):
    """One token's program-1 row under ``MLA_CACHE_FP8``: r = `DsaRMSNormSumSq_v1{KVL, EPS}` of kv's first KVL words, y_i =
    `F32Mul(F32Mul(r, f32(kv_i)), f32(w_i))`; latent = [`F2fpBf16`(y) | `RoPEHeadGptJ_v2{R}`(kv's last R, cs)] (kv_c_out and
    k_pe_out); cache = `F32ToE4m3Sat` of y and of the f32 rotation (`dsa.rope_interleaved`), each divided by SCALE."""
    check_row(S.KVL, S.R, S.EPS, S.SCALE)
    o = D.word_ops(B)
    r = B.call(bind(DN.DsaRMSNormSumSq, N=S.KVL, EPS=S.EPS), kv[0:S.KVL])
    y = [o.mul(o.mul(r, o.cvt(kv[i])), o.cvt(w[i])) for i in range(S.KVL)]
    kpe = B.call(bind(RoPEHeadGptJV2, D=S.R), kv[S.KVL:S.KVL + S.R], cs)
    rot = D.rope_interleaved(o, [o.cvt(kv[S.KVL + i]) for i in range(S.R)], cs, S.R)
    div = _scaled(o, S.SCALE)
    latent = Coll(Array(S.KVL + S.R, BF16), concat([*(B.call(P.F2fpBf16, v).refs for v in y), kpe.refs]))
    return tuple_of(latent, _row(S.KVL + S.R, [o.e4m3(div(v)) for v in y + rot]))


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


DSA_E4M3_COMPOSITES = [DsaLatentRowE4m3, DsaMqaQCuteDslHead, DsaMqaQCuteDsl, DsaIndexerQCuteDslHead, DsaIndexerQCuteDsl]
