"""The scaled matmul ``out = scaled(x_q · weight_qᵀ)`` on one token row, its operands quantised words with their scales, and the
linear that quantises a bf16 row first. K is ``depth``, N ``width``, G ``group_size``.

    ScaledMatmul_v1{depth, width, format, group_size, scales, scale_order, step, bias, groups}
        (x: K q, x_scale, weight: N x K q, weight_scale, [bias: N bf16 | out_scale: f32]) -> N bf16   (groups: each port that many)
    ScaledLinear_v1{depth, width, format, group_size, scales, scale_order, step, bias, quantization}
        (x: K bf16, weight, weight_scale, [bias]) -> (x_q, x_scale, out), or out where the quantiser's words stay in the kernel

``format`` and ``scales`` fix the words and the scales' layout (`LAYOUTS`):

    e4m3  tensor  x_scale f32, weight_scale f32; out = bf16(sw * (sx * acc)) under scale_order activation_first, bf16(sx * (sw *
                  acc)) under weight_first, an FMA with f32(bias) in place of the outer product under bias; acc K/32 ``step``s
                  from +0 (`ScaledMatmulAccumulator_v1`)
    e4m3  block   x_scale K/G f32, weight_scale cdiv(N, G) x K/G f32; per k block, acc = FFMA(temp, sx[kb] * sw[n/G][kb], acc),
                  temp G/32 ``step``s from +0; each weight block's K/G scale products once (`ScaledMatmulTile_v1`)
    mxf8  block   x_scale K/128 UE8M0, weight_scale cdiv(N, 128) x K/128 UE8M0; K/32 ``step``s, the scales inside the step
    mxf8  rows    the same, weight_scale N rows of K/128 UE8M0 bytes padded to whole 32-bit words, as DeepGEMM stores it
    nvfp4 rows    x_scale K/16 UE4M3, weight_scale N x K/16 UE4M3, out_scale f32; out = bf16(out_scale * acc), acc K/64 ``step``s
    int8  channel x_scale f32, weight_scale N f32; core's `ScaledMmS8Coordinate` per element

``quantization`` is the row quantiser `ScaledLinear_v1` calls (`QUANTIZERS`); `launch` binds the statics from a launch.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, Explicit, concat, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["LAYOUTS", "QUANTIZERS", "ScaledMatmul", "ScaledMatmulTile", "ScaledMatmulElement", "ScaledMatmulAccumulator", "ScaledLinear", "SCALE_ORDERS",
           "launch", "weight_blocks"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
BYTE = Array(8, BL.BIT)
E2M1 = Array(4, BL.BIT)

#: the per-tensor epilogue's orders: the activation's scale applied to the accumulator first (vLLM's sm_90 swap_ab), or the weight's
SCALE_ORDERS = ("activation_first", "weight_first")
#: (format, scales) -> (the element word, its k step, the scale group G when the format fixes it)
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
    if (S.format, S.scales) not in LAYOUTS:
        raise ValueError(f"ScaledMatmul: no layout {S.scales!r} of {S.format!r} (layouts: {sorted(LAYOUTS)})")
    word, step, g = LAYOUTS[(S.format, S.scales)]
    if g is not None and S.group_size != g:
        raise ValueError(f"ScaledMatmul: {S.format} scales groups of {g} (group_size={S.group_size})")
    if S.scales == "block" and not (S.group_size and S.group_size % step == 0):
        raise ValueError(f"ScaledMatmul: a block's group_size={S.group_size} is a multiple of the k step {step}")
    if S.depth % step or (S.group_size and S.depth % S.group_size):
        raise ValueError(f"ScaledMatmul: depth={S.depth} is a multiple of the k step {step} and of group_size={S.group_size}")
    if S.scales == "tensor" and S.scale_order not in SCALE_ORDERS:
        raise ValueError(f"ScaledMatmul: scale_order is one of {SCALE_ORDERS} (scale_order={S.scale_order!r})")
    if (S.scale_order is not None or S.bias) and S.scales != "tensor":
        raise ValueError("ScaledMatmul: scale_order and bias are the per-tensor epilogue's")
    return word, step


# --- the accumulator and one output word -------------------------------------------------------------------------------------

def _dot_signature(S):
    return (("x", Array(S.depth, BYTE)), ("weight", Array(S.depth, BYTE))), F32


def _dot(B, S, x, w):
    """depth/32 ``step`` steps in ascending k from +0."""
    acc = _Bits(B).word(0, 32)
    for s in range(S.depth // 32):
        acc = B.call(S.step, acc, x[32 * s:32 * s + 32], w[32 * s:32 * s + 32])
    return acc


ScaledMatmulAccumulator = CompositeDefinition("ScaledMatmulAccumulator", 1, ("depth", "step"), _dot_signature, _dot, doc=_dot.__doc__,
                                    conformance="exact-model-tested")


def _column_signature(S):
    word, _ = _check(S)
    if S.scales == "tensor":
        return (("x", Array(S.depth, word)), ("x_scale", F32), ("weight", Array(S.depth, word)), ("weight_scale", F32)) + \
            ((("bias", BF16),) if S.bias else ()), BF16
    nk = S.depth // S.group_size
    if S.scales == "block" and S.format == "e4m3":
        return (("x", Array(S.depth, word)), ("scale", Array(nk, F32)), ("weight", Array(S.depth, word))), BF16
    ports = (("x", Array(S.depth, word)), ("x_scale", Array(nk, BYTE)), ("weight", Array(S.depth, word)), ("weight_scale", Array(nk, BYTE)))
    return ports + ((("out_scale", F32),) if S.format == "nvfp4" else ()), BF16


def _column(B, S, x, *rest):
    """One output word. e4m3 block: the tile scale products ``scale`` are read, each the FMUL its weight block shares."""
    if S.scales == "tensor":
        sx, w, sw, *bias = rest
        acc = B.call(bind(ScaledMatmulAccumulator, depth=S.depth, step=S.step), x, w)
        inner, outer = (sx, sw) if S.scale_order == "activation_first" else (sw, sx)
        t = B.call(SC.F32Mul, inner, acc)
        y = B.call(SC.F32Fma, outer, t, B.call(SC.Bf16ToF32, bias[0])) if S.bias else B.call(SC.F32Mul, outer, t)
        return B.call(BG.F2fpBf16, y)
    c = _Bits(B)
    if S.format == "e4m3":
        s, w = rest
        acc = c.word(0, 32)
        for kb in range(S.depth // S.group_size):
            temp = c.word(0, 32)
            for st in range(S.group_size // 32):
                lo = kb * S.group_size + 32 * st
                temp = B.call(S.step, temp, x[lo:lo + 32], w[lo:lo + 32])
            acc = B.call(SC.F32Fma, temp, s[kb], acc)
        return B.call(BG.F2fpBf16, acc)
    if S.format == "mxf8":
        sx, w, sw = rest
        acc = BG._zero_acc(B)
        for st in range(S.depth // 32):
            g = 32 * st // S.group_size
            acc = B.call(S.step, acc, x[32 * st:32 * st + 32], w[32 * st:32 * st + 32], sx[g], sw[g])
        return B.call(BG.F2fpBf16, acc)
    sx, w, sw, out_scale = rest
    acc = c.word(0, 32)
    per = 64 // S.group_size
    for st in range(S.depth // 64):
        acc = B.call(S.step, acc, x[64 * st:64 * st + 64], w[64 * st:64 * st + 64], sx[per * st:per * st + per],
                     sw[per * st:per * st + per])
    return B.call(BG.F2fpBf16, B.call(SC.F32Mul, out_scale, acc))


ScaledMatmulElement = CompositeDefinition("ScaledMatmulElement", 1, ("depth", "format", "group_size", "scales", "scale_order", "step", "bias"), _column_signature,
                                       _column, doc=_column.__doc__, conformance="exact-model-tested")


def _block_signature(S):
    nk = S.depth // S.group_size
    return ((("x", Array(S.depth, BYTE)), ("x_scale", Array(nk, F32)), ("weight", Array(S.group_size, Array(S.depth, BYTE))), ("weight_scale", Array(nk, F32))),
            Array(S.group_size, BF16))


def _block(B, S, x, sx, w, sw):
    """One e4m3 weight block's G output words: its K/G scale products once, then the G columns reading them."""
    s = B.batch(SC.F32Mul, sx, sw, axes=(0, 0))
    return B.batch(_e4m3_column(S), x, s, w, axes=(None, None, 0))


ScaledMatmulTile = CompositeDefinition("ScaledMatmulTile", 1, ("depth", "group_size", "step"), _block_signature, _block, doc=_block.__doc__,
                                      conformance="exact-model-tested")


def _e4m3_column(S):
    return bind(ScaledMatmulElement, depth=S.depth, format="e4m3", group_size=S.group_size, scales="block", scale_order=None, step=S.step, bias=False)


# --- the operation ---------------------------------------------------------------------------------------------------------------

def _row_signature(S):
    word, _ = _check(S)
    K, N, G = S.depth, S.width, S.group_size
    if S.scales == "tensor":
        ports = (("x", Array(K, word)), ("x_scale", F32), ("weight", Array(N, Array(K, word))), ("weight_scale", F32))
        return ports + ((("bias", Array(N, BF16)),) if S.bias else ()), Array(N, BF16)
    if S.scales == "channel":
        return (("x", Array(K, word)), ("x_scale", F32), ("weight", Array(N, Array(K, word))), ("weight_scale", Array(N, F32))), Array(N, BF16)
    nk = K // G
    s = F32 if S.format == "e4m3" else BYTE
    rows = {"block": weight_blocks(N, G), "rows": N}[S.scales]
    width = _packed(nk) if S.format == "mxf8" and S.scales == "rows" else nk
    ports = (("x", Array(K, word)), ("x_scale", Array(nk, s)), ("weight", Array(N, Array(K, word))), ("weight_scale", Array(rows, Array(width, s))))
    return ports + ((("out_scale", F32),) if S.format == "nvfp4" else ()), Array(N, BF16)


def _signature(S):
    if S.groups is None:
        return _row_signature(S)
    params, ret = _row_signature(S)
    return tuple((n, Array(S.groups, t)) for n, t in params), Array(S.groups, ret)


def _row(B, S, x, sx, w, sw, *extra):
    K, N, G = S.depth, S.width, S.group_size
    if S.scales == "channel":
        return B.batch(bind(BG.ScaledMmS8Coordinate, K=K, DOT=S.step), x, sx, w, sw, axes=(None, None, 0, 0))
    if S.scales == "tensor":
        col = bind(ScaledMatmulElement, depth=K, format=S.format, group_size=G, scales="tensor", scale_order=S.scale_order, step=S.step, bias=S.bias)
        return B.batch(col, x, sx, w, sw, *extra, axes=(None, None, 0, None) + ((0,) if S.bias else ()))
    if S.format == "nvfp4":
        col = bind(ScaledMatmulElement, depth=K, format="nvfp4", group_size=G, scales="rows", scale_order=None, step=S.step, bias=False)
        return B.batch(col, x, sx, w, sw, extra[0], axes=(None, None, 0, 0, None))
    if S.format == "mxf8":
        if S.scales == "rows":
            nk = K // G
            if _packed(nk) != nk:
                sw = Coll(Array(N, Array(nk, BYTE)), concat([sw[n][0:nk].refs for n in range(N)]))
            return B.batch(_mx_column(S), x, sx, w, sw, axes=(None, None, 0, 0))
        parts = [B.batch(_mx_column(S), x, sx, w[nb * G:min((nb + 1) * G, N)], sw[nb], axes=(None, None, 0, None))
                 for nb in range(weight_blocks(N, G))]
        return Coll(Array(N, BF16), concat([p.refs for p in parts]))
    block = bind(ScaledMatmulTile, depth=K, group_size=G, step=S.step)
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
    return bind(ScaledMatmulElement, depth=S.depth, format="mxf8", group_size=S.group_size, scales="rows", scale_order=None, step=S.step, bias=False)


def _body(B, S, *ports):
    """Column n over the weight row ``weight[n]`` and its scales: per tensor, per channel, its weight block's row
    ``weight_scale[n // G]`` (block) or its own row (rows). With groups, that many independent rows, each a Call of the Definition without groups."""
    if S.groups is None:
        return _row(B, S, *ports)
    inner = bind(ScaledMatmul, depth=S.depth, width=S.width, format=S.format, group_size=S.group_size, scales=S.scales, scale_order=S.scale_order, step=S.step, bias=S.bias, groups=None)
    return B.batch(inner, *ports, axes=(0,) * len(ports))


ScaledMatmul = CompositeDefinition("ScaledMatmul", 1, ("depth", "width", "format", "group_size", "scales", "scale_order", "step", "bias", "groups"), _signature, _body,
                                 doc=_body.__doc__, conformance="exact-model-tested")


# --- the linear: a bf16 row quantised, then the GEMM ---------------------------------------------------------------------------

def _quantizer(name: str, K: int, G):
    """The row quantiser's Definition, `operations.quant`'s Quantize."""
    from operations.quant.quantize import Quantize

    group, scaling, routine, scale_format = {
        ("e4m3", "absmax"): (K, "absmax", "per_token", "f32"),
        ("e4m3", "ue8m0"): (G, "power_of_two", "per_group", "f32"),
        ("e4m3", "flashinfer"): (128, "absmax", "flashinfer", "f32"),
        ("mxf8", "ue8m0"): (128, "power_of_two", "per_group", "ue8m0"),
        ("int8", "absmax"): (K, "absmax", "int8_exact", "f32"),
    }[name]
    return bind(Quantize, width=K, group_size=group, format="int8" if name[0] == "int8" else "e4m3", scaling=scaling,
                routine=routine, scale_format=scale_format)


#: (format, quantization) -> whether the quantised row and its scales leave the kernel
QUANTIZERS = {("e4m3", "absmax"): True, ("e4m3", "ue8m0"): True, ("e4m3", "flashinfer"): False, ("mxf8", "ue8m0"): True,
              ("int8", "absmax"): True}


def _gemm(S):
    return bind(ScaledMatmul, depth=S.depth, width=S.width, format=S.format, group_size=S.group_size, scales=S.scales, scale_order=S.scale_order, step=S.step, bias=S.bias, groups=None)


def _linear_signature(S):
    if (S.format, S.quantization) not in QUANTIZERS:
        raise ValueError(f"ScaledLinear: no quantiser {S.quantization!r} of {S.format!r} (quantisers: {sorted(QUANTIZERS)})")
    params, y = _gemm(S).signature()
    names = dict(params)
    ins = (("x", Array(S.depth, BF16)), ("weight", names["weight"]), ("weight_scale", names["weight_scale"]))
    ins += (("bias", names["bias"]),) if S.bias else ()
    if not QUANTIZERS[(S.format, S.quantization)]:
        return ins, y
    return ins, Tuple(names["x"], names["x_scale"], y)


def _linear(B, S, x, w, sw, *bias):
    """The row quantiser (`QUANTIZERS`), then `ScaledMatmul_v1` over its words and scales."""
    q = B.call(_quantizer((S.format, S.quantization), S.depth, S.group_size), x)
    scale = q[1].reshape(dict(_gemm(S).signature()[0])["x_scale"])
    y = B.call(_gemm(S), q[0], scale, w, sw, *bias)
    return tuple_of(q[0], scale, y) if QUANTIZERS[(S.format, S.quantization)] else y


ScaledLinear = CompositeDefinition("ScaledLinear", 1, ("depth", "width", "format", "group_size", "scales", "scale_order", "step", "bias", "quantization"),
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
    base = dict(depth=k, width=n, scale_order=None, bias=False)
    if op == "cutlass_scaled_mm":
        return dict(base, format="e4m3", group_size=None, scales="tensor", scale_order="activation_first" if hopper else "weight_first", step=e4m3, bias=bias)
    if op == "cutlass_scaled_mm_blockwise":
        return dict(base, format="e4m3", group_size=128, scales="block", step=e4m3)
    if op == "dynamic_flashinfer_deepgemm_blockscale_gemm":
        if not hopper:
            raise ValueError(f"launch: {op} runs on sm_90 (cc {cc})")
        return dict(base, format="e4m3", group_size=128, scales="block", step=e4m3,
                    quantization="ue8m0" if tokens >= DEEPGEMM_FROM_TOKENS else "flashinfer")
    if op == "fp8_gemm_nt":
        return dict(base, format="mxf8", group_size=128, scales="rows", step=BG.E4m3Mxf8Dot32)
    if op == "cutlass_scaled_fp4_mm":
        return dict(base, format="nvfp4", group_size=16, scales="rows", step=BG.BlackwellNvf4OmmaDot64)
    if op == "int8_scaled_mm":
        return dict(base, format="int8", group_size=None, scales="channel", step=BG.BlackwellS8ImmaDot32)
    raise ValueError(f"launch: no scaled GEMM {op!r}")
