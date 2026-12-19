"""The scaled GEMM ``y = scaled(x_q · W_qᵀ)`` on one token row, its operands quantised words with their scales, and the linear
that quantises a bf16 row first.

    ScaledGemm_v1{K, N, FORMAT, G, SCALES, SWAP, DOT, BIAS, H}
        (x: K q, x_scale, weight: N x K q, weight_scale, [bias: N bf16 | alpha: f32]) -> N bf16   (H: each port H of them)
    ScaledLinear_v1{K, N, FORMAT, G, SCALES, SWAP, DOT, BIAS, QUANTIZATION}
        (x: K bf16, weight, weight_scale, [bias]) -> (x_q, x_scale, y), or y where the quantiser's words stay in the kernel

``FORMAT`` and ``SCALES`` fix the words and the scales' layout (`LAYOUTS`):

    e4m3  tensor  x_scale f32, weight_scale f32; y = bf16(sw * (sx * acc)) under SWAP, bf16(sx * (sw * acc)) without, an FMA
                  with f32(bias) in place of the outer product under BIAS; acc K/32 ``DOT`` steps from +0 (`ScaledGemmDot_v1`)
    e4m3  block   x_scale K/G f32, weight_scale cdiv(N, G) x K/G f32; per k block, acc = FFMA(temp, sx[kb] * sw[n/G][kb], acc),
                  temp G/32 ``DOT`` steps from +0; each weight block's K/G scale products once (`ScaledGemmBlock_v1`)
    mxf8  block   x_scale K/128 UE8M0, weight_scale cdiv(N, 128) x K/128 UE8M0; K/32 ``DOT`` steps (the scales inside the step)
    mxf8  rows    the same, weight_scale N rows of K/128 UE8M0 bytes padded to whole 32-bit words, as DeepGEMM stores it
    nvfp4 rows    x_scale K/16 UE4M3, weight_scale N x K/16 UE4M3, alpha f32; y = bf16(alpha * acc), acc K/64 ``DOT`` steps
    int8  channel x_scale f32, weight_scale N f32; core's `ScaledMmS8Coordinate` per column

``QUANTIZATION`` is the row quantiser `ScaledLinear_v1` calls (`QUANTIZERS`); `launch` binds the statics from a launch.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, Explicit, concat, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["LAYOUTS", "QUANTIZERS", "ScaledGemm", "ScaledGemmBlock", "ScaledGemmColumn", "ScaledGemmDot", "ScaledLinear",
           "launch", "weight_blocks"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
BYTE = Array(8, BL.BIT)
E2M1 = Array(4, BL.BIT)

#: (FORMAT, SCALES) -> (the element word, its k step, the scale group G when the format fixes it)
LAYOUTS = {
    ("e4m3", "tensor"): (BYTE, 32, None),
    ("e4m3", "block"): (BYTE, 32, None),
    ("mxf8", "block"): (BYTE, 32, 128),
    ("mxf8", "rows"): (BYTE, 32, 128),
    ("nvfp4", "rows"): (E2M1, 64, 16),
    ("int8", "channel"): (BYTE, 32, None),
}


def weight_blocks(N: int, G: int) -> int:
    """The weight-block rows of a block scale for N output rows: a merged linear's last part may end mid-block."""
    return -(-N // G)


def _packed(nk: int) -> int:
    return 4 * -(-nk // 4)


class _Bits:
    """A body's constant bits, each called once, and words written with them."""

    def __init__(self, B):
        self.B, self.refs = B, {}

    def word(self, value: int, width: int) -> Coll:
        bits = []
        for i in range(width):
            b = (value >> i) & 1
            if b not in self.refs:
                self.refs[b] = self.B.call(BL.constant(b)).refs[0]
            bits.append(self.refs[b])
        return Coll(Array(width, BL.BIT), Explicit(tuple(bits)))


def _check(S) -> tuple:
    if (S.FORMAT, S.SCALES) not in LAYOUTS:
        raise ValueError(f"ScaledGemm: no layout {S.SCALES!r} of {S.FORMAT!r} (layouts: {sorted(LAYOUTS)})")
    word, step, g = LAYOUTS[(S.FORMAT, S.SCALES)]
    if g is not None and S.G != g:
        raise ValueError(f"ScaledGemm: {S.FORMAT} scales groups of {g} (G={S.G})")
    if S.SCALES == "block" and not (S.G and S.G % step == 0):
        raise ValueError(f"ScaledGemm: a block's G={S.G} is a multiple of the k step {step}")
    if S.K % step or (S.G and S.K % S.G):
        raise ValueError(f"ScaledGemm: K={S.K} is a multiple of the k step {step} and of G={S.G}")
    if (S.SWAP is not None or S.BIAS) and S.SCALES != "tensor":
        raise ValueError("ScaledGemm: SWAP and BIAS are the per-tensor epilogue's")
    return word, step


# --- the accumulator and one output word -------------------------------------------------------------------------------------

def _dot_signature(S):
    return (("x", Array(S.K, BYTE)), ("weight", Array(S.K, BYTE))), F32


def _dot(B, S, x, w):
    """K/32 ``DOT`` steps in ascending k from +0."""
    acc = _Bits(B).word(0, 32)
    for s in range(S.K // 32):
        acc = B.call(S.DOT, acc, x[32 * s:32 * s + 32], w[32 * s:32 * s + 32])
    return acc


ScaledGemmDot = CompositeDefinition("ScaledGemmDot", 1, ("K", "DOT"), _dot_signature, _dot, doc=_dot.__doc__,
                                    conformance="exact-model-tested")


def _column_signature(S):
    word, _ = _check(S)
    if S.SCALES == "tensor":
        return (("x", Array(S.K, word)), ("x_scale", F32), ("weight", Array(S.K, word)), ("weight_scale", F32)) + \
            ((("bias", BF16),) if S.BIAS else ()), BF16
    nk = S.K // S.G
    if S.SCALES == "block" and S.FORMAT == "e4m3":
        return (("x", Array(S.K, word)), ("scale", Array(nk, F32)), ("weight", Array(S.K, word))), BF16
    ports = (("x", Array(S.K, word)), ("x_scale", Array(nk, BYTE)), ("weight", Array(S.K, word)), ("weight_scale", Array(nk, BYTE)))
    return ports + ((("alpha", F32),) if S.FORMAT == "nvfp4" else ()), BF16


def _column(B, S, x, *rest):
    """One output word. e4m3 block: the tile scale products ``scale`` are read, each the FMUL its weight block shares."""
    if S.SCALES == "tensor":
        sx, w, sw, *bias = rest
        acc = B.call(bind(ScaledGemmDot, K=S.K, DOT=S.DOT), x, w)
        inner, outer = (sx, sw) if S.SWAP else (sw, sx)
        t = B.call(SC.F32Mul, inner, acc)
        y = B.call(SC.F32Fma, outer, t, B.call(SC.Bf16ToF32, bias[0])) if S.BIAS else B.call(SC.F32Mul, outer, t)
        return B.call(BG.F2fpBf16, y)
    c = _Bits(B)
    if S.FORMAT == "e4m3":
        s, w = rest
        acc = c.word(0, 32)
        for kb in range(S.K // S.G):
            temp = c.word(0, 32)
            for st in range(S.G // 32):
                lo = kb * S.G + 32 * st
                temp = B.call(S.DOT, temp, x[lo:lo + 32], w[lo:lo + 32])
            acc = B.call(SC.F32Fma, temp, s[kb], acc)
        return B.call(BG.F2fpBf16, acc)
    if S.FORMAT == "mxf8":
        sx, w, sw = rest
        acc = BG._zero_acc(B)
        for st in range(S.K // 32):
            g = 32 * st // S.G
            acc = B.call(S.DOT, acc, x[32 * st:32 * st + 32], w[32 * st:32 * st + 32], sx[g], sw[g])
        return B.call(BG.F2fpBf16, acc)
    sx, w, sw, alpha = rest
    acc = c.word(0, 32)
    per = 64 // S.G
    for st in range(S.K // 64):
        acc = B.call(S.DOT, acc, x[64 * st:64 * st + 64], w[64 * st:64 * st + 64], sx[per * st:per * st + per],
                     sw[per * st:per * st + per])
    return B.call(BG.F2fpBf16, B.call(SC.F32Mul, alpha, acc))


ScaledGemmColumn = CompositeDefinition("ScaledGemmColumn", 1, ("K", "FORMAT", "G", "SCALES", "SWAP", "DOT", "BIAS"), _column_signature,
                                       _column, doc=_column.__doc__, conformance="exact-model-tested")


def _block_signature(S):
    nk = S.K // S.G
    return ((("x", Array(S.K, BYTE)), ("x_scale", Array(nk, F32)), ("weight", Array(S.G, Array(S.K, BYTE))), ("weight_scale", Array(nk, F32))),
            Array(S.G, BF16))


def _block(B, S, x, sx, w, sw):
    """One e4m3 weight block's G output words: its K/G scale products once, then the G columns reading them."""
    s = B.batch(SC.F32Mul, sx, sw, axes=(0, 0))
    return B.batch(_e4m3_column(S), x, s, w, axes=(None, None, 0))


ScaledGemmBlock = CompositeDefinition("ScaledGemmBlock", 1, ("K", "G", "DOT"), _block_signature, _block, doc=_block.__doc__,
                                      conformance="exact-model-tested")


def _e4m3_column(S):
    return bind(ScaledGemmColumn, K=S.K, FORMAT="e4m3", G=S.G, SCALES="block", SWAP=None, DOT=S.DOT, BIAS=False)


# --- the operation ---------------------------------------------------------------------------------------------------------------

def _row_signature(S):
    word, _ = _check(S)
    K, N, G = S.K, S.N, S.G
    if S.SCALES == "tensor":
        ports = (("x", Array(K, word)), ("x_scale", F32), ("weight", Array(N, Array(K, word))), ("weight_scale", F32))
        return ports + ((("bias", Array(N, BF16)),) if S.BIAS else ()), Array(N, BF16)
    if S.SCALES == "channel":
        return (("x", Array(K, word)), ("x_scale", F32), ("weight", Array(N, Array(K, word))), ("weight_scale", Array(N, F32))), Array(N, BF16)
    nk = K // G
    s = F32 if S.FORMAT == "e4m3" else BYTE
    rows = {"block": weight_blocks(N, G), "rows": N}[S.SCALES]
    width = _packed(nk) if S.FORMAT == "mxf8" and S.SCALES == "rows" else nk
    ports = (("x", Array(K, word)), ("x_scale", Array(nk, s)), ("weight", Array(N, Array(K, word))), ("weight_scale", Array(rows, Array(width, s))))
    return ports + ((("alpha", F32),) if S.FORMAT == "nvfp4" else ()), Array(N, BF16)


def _signature(S):
    if S.H is None:
        return _row_signature(S)
    params, ret = _row_signature(S)
    return tuple((n, Array(S.H, t)) for n, t in params), Array(S.H, ret)


def _row(B, S, x, sx, w, sw, *extra):
    K, N, G = S.K, S.N, S.G
    if S.SCALES == "channel":
        return B.batch(bind(BG.ScaledMmS8Coordinate, K=K, DOT=S.DOT), x, sx, w, sw, axes=(None, None, 0, 0))
    if S.SCALES == "tensor":
        col = bind(ScaledGemmColumn, K=K, FORMAT=S.FORMAT, G=G, SCALES="tensor", SWAP=S.SWAP, DOT=S.DOT, BIAS=S.BIAS)
        return B.batch(col, x, sx, w, sw, *extra, axes=(None, None, 0, None) + ((0,) if S.BIAS else ()))
    if S.FORMAT == "nvfp4":
        col = bind(ScaledGemmColumn, K=K, FORMAT="nvfp4", G=G, SCALES="rows", SWAP=None, DOT=S.DOT, BIAS=False)
        return B.batch(col, x, sx, w, sw, extra[0], axes=(None, None, 0, 0, None))
    if S.FORMAT == "mxf8":
        if S.SCALES == "rows":
            nk = K // G
            if _packed(nk) != nk:
                sw = Coll(Array(N, Array(nk, BYTE)), concat([sw[n][0:nk].refs for n in range(N)]))
            return B.batch(_mx_column(S), x, sx, w, sw, axes=(None, None, 0, 0))
        parts = [B.batch(_mx_column(S), x, sx, w[nb * G:min((nb + 1) * G, N)], sw[nb], axes=(None, None, 0, None))
                 for nb in range(weight_blocks(N, G))]
        return Coll(Array(N, BF16), concat([p.refs for p in parts]))
    block = bind(ScaledGemmBlock, K=K, G=G, DOT=S.DOT)
    full, r = divmod(N, G)
    if not r:
        out = B.batch(block, x, sx, w.reshape(Array(full, Array(G, Array(K, BYTE)))), sw, axes=(None, None, 0, 0))
        return Coll(Array(N, BF16), out.refs)
    parts = []
    if full:
        blocks = Coll(Array(full, Array(G, Array(K, BYTE))), w[0:full * G].refs)
        parts.append(B.batch(block, x, sx, blocks, Coll(Array(full, Array(K // G, F32)), sw[0:full].refs), axes=(None, None, 0, 0)))
    s = B.batch(SC.F32Mul, sx, sw[full], axes=(0, 0))
    parts.append(B.batch(_e4m3_column(S), x, s, w[full * G:N], axes=(None, None, 0)))
    return Coll(Array(N, BF16), concat([p.refs for p in parts]))


def _mx_column(S):
    return bind(ScaledGemmColumn, K=S.K, FORMAT="mxf8", G=S.G, SCALES="rows", SWAP=None, DOT=S.DOT, BIAS=False)


def _body(B, S, *ports):
    """Column n over the weight row ``weight[n]`` and its scales: per tensor, per channel, its weight block's row
    ``weight_scale[n // G]`` (block) or its own row (rows). With H, H independent rows, each a Call of the H-less Definition."""
    if S.H is None:
        return _row(B, S, *ports)
    inner = bind(ScaledGemm, K=S.K, N=S.N, FORMAT=S.FORMAT, G=S.G, SCALES=S.SCALES, SWAP=S.SWAP, DOT=S.DOT, BIAS=S.BIAS, H=None)
    return B.batch(inner, *ports, axes=(0,) * len(ports))


ScaledGemm = CompositeDefinition("ScaledGemm", 1, ("K", "N", "FORMAT", "G", "SCALES", "SWAP", "DOT", "BIAS", "H"), _signature, _body,
                                 doc=_body.__doc__, conformance="exact-model-tested")


# --- the linear: a bf16 row quantised, then the GEMM ---------------------------------------------------------------------------

def _quantizer(name: str, K: int, G):
    """The row quantiser's Definition, owned by the quantisation family."""
    from op_circuits.registry import boolean_deepgemm as BDG
    from op_circuits.registry import boolean_fp8 as BF8
    from op_circuits.registry import boolean_int8 as BI8

    return {
        ("e4m3", "absmax"): lambda: bind(BF8.Fp8ActQuantV2, K=K),
        ("e4m3", "ue8m0"): lambda: bind(BDG.Fp8GroupQuantUe8m0V2, K=K, G=G),
        ("e4m3", "flashinfer"): lambda: bind(BDG.FlashInferFp8Quant1x128V2, K=K),
        ("mxf8", "ue8m0"): lambda: bind(BDG.Fp8GroupQuantUe8m0ByteV2, K=K),
        ("int8", "absmax"): lambda: bind(BI8.Int8RowQuantV2, K=K),
    }[name]()


#: (FORMAT, QUANTIZATION) -> whether the quantised row and its scales leave the kernel
QUANTIZERS = {("e4m3", "absmax"): True, ("e4m3", "ue8m0"): True, ("e4m3", "flashinfer"): False, ("mxf8", "ue8m0"): True,
              ("int8", "absmax"): True}


def _gemm(S):
    return bind(ScaledGemm, K=S.K, N=S.N, FORMAT=S.FORMAT, G=S.G, SCALES=S.SCALES, SWAP=S.SWAP, DOT=S.DOT, BIAS=S.BIAS, H=None)


def _linear_signature(S):
    if (S.FORMAT, S.QUANTIZATION) not in QUANTIZERS:
        raise ValueError(f"ScaledLinear: no quantiser {S.QUANTIZATION!r} of {S.FORMAT!r} (quantisers: {sorted(QUANTIZERS)})")
    params, y = _gemm(S).signature()
    names = dict(params)
    ins = (("x", Array(S.K, BF16)), ("weight", names["weight"]), ("weight_scale", names["weight_scale"]))
    ins += (("bias", names["bias"]),) if S.BIAS else ()
    if not QUANTIZERS[(S.FORMAT, S.QUANTIZATION)]:
        return ins, y
    return ins, Tuple(names["x"], names["x_scale"], y)


def _linear(B, S, x, w, sw, *bias):
    """The row quantiser (`QUANTIZERS`), then `ScaledGemm_v1` over its words and scales."""
    q = B.call(_quantizer((S.FORMAT, S.QUANTIZATION), S.K, S.G), x)
    y = B.call(_gemm(S), q[0], q[1], w, sw, *bias)
    return tuple_of(q[0], q[1], y) if QUANTIZERS[(S.FORMAT, S.QUANTIZATION)] else y


ScaledLinear = CompositeDefinition("ScaledLinear", 1, ("K", "N", "FORMAT", "G", "SCALES", "SWAP", "DOT", "BIAS", "QUANTIZATION"),
                                   _linear_signature, _linear, doc=_linear.__doc__, conformance="exact-model-tested")


# --- the launch rule -----------------------------------------------------------------------------------------------------------

#: the launch tokens from which vLLM's sm_90 block-FP8 linear hands FlashInfer's launch to DeepGEMM
DEEPGEMM_FROM_TOKENS = 32


def launch(op: str, cc: tuple[int, int], k: int, n: int, tokens: int = 1, bias: bool = False) -> dict:
    """The statics of the scaled GEMM or linear a launch runs: ``op`` the vLLM op (`cutlass_scaled_mm`, the per-tensor
    e4m3 GEMM; `cutlass_scaled_mm_blockwise`; `dynamic_flashinfer_deepgemm_blockscale_gemm`, the sm_90 block linear;
    `fp8_gemm_nt`, DeepGEMM's sm_100 GEMM over its stored scale rows; `cutlass_scaled_fp4_mm`; `int8_scaled_mm`), ``cc`` the
    GPU's compute capability, (``k``, ``n``) the weight's shape, ``tokens`` the launch's rows."""
    hopper = cc[0] == 9
    e4m3 = {9: BG.HopperE4m3QgmmaDot32, 12: BG.BlackwellE4m3QmmaDot32}.get(cc[0])
    if (e4m3 is None) == (op != "fp8_gemm_nt"):
        raise ValueError(f"launch: no {op} on cc {cc}")
    base = dict(K=k, N=n, SWAP=None, BIAS=False)
    if op == "cutlass_scaled_mm":
        return dict(base, FORMAT="e4m3", G=None, SCALES="tensor", SWAP=hopper, DOT=e4m3, BIAS=bias)
    if op == "cutlass_scaled_mm_blockwise":
        return dict(base, FORMAT="e4m3", G=128, SCALES="block", DOT=e4m3)
    if op == "dynamic_flashinfer_deepgemm_blockscale_gemm":
        if not hopper:
            raise ValueError(f"launch: {op} runs on sm_90 (cc {cc})")
        return dict(base, FORMAT="e4m3", G=128, SCALES="block", DOT=e4m3,
                    QUANTIZATION="ue8m0" if tokens >= DEEPGEMM_FROM_TOKENS else "flashinfer")
    if op == "fp8_gemm_nt":
        return dict(base, FORMAT="mxf8", G=128, SCALES="rows", DOT=BG.E4m3Mxf8Dot32)
    if op == "cutlass_scaled_fp4_mm":
        return dict(base, FORMAT="nvfp4", G=16, SCALES="rows", DOT=BG.BlackwellNvf4OmmaDot64)
    if op == "int8_scaled_mm":
        return dict(base, FORMAT="int8", G=None, SCALES="channel", DOT=BG.BlackwellS8ImmaDot32)
    raise ValueError(f"launch: no scaled GEMM {op!r}")
