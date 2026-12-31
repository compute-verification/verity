"""The gates a program may use, and what each costs.

`Gates.lean` and `Arith.lean` hold the same tables, and say what each gate computes. Flags, counts and tokens use the first
list. Float32 numbers, held as bits, use the second.
"""
import dataclasses, struct
from .frontend import Family, gate

CONTROL = ["flag", "const", "ceilDiv", "bit", "and", "add", "sub", "min", "lt", "eq", "embed", "kv", "attn0", "attn", "mlp", "sample"]
FLOATS = ["fconst", "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fexp", "fneg", "fmax", "flt", "select", "ftanh", "flog",
          "ffma", "le", "to16", "to32"]
ROOM = 32  # codes set aside for each parameter's worth of FLOATS

# Two-input Boolean gates in the shared library's circuit for each gate, by that circuit's name. `tests/integrations/jax`
# counts them again. Gates not listed only steer the program, and have no price yet.
PRICES = {
    "fadd": ("F32Add_v1", 2322), "fsub": ("F32Sub_v1", 2236), "fmul": ("F32Mul_v1", 7190), "fdiv": ("F32Div_v1", 8361),
    "fsqrt": ("F32Sqrt_v1", 2826), "fexp": ("F32ExpRn_v1", 51437), "flog": ("F32LogRn_v1", 30671),
    "ftanh": ("F32TanhRn_v1", 60564), "fneg": ("F32Neg_v1", 1), "fmax": ("F32MaxRef_v1", 584), "flt": ("F32GtStrict_v1", 539),
    "ffma": ("F32Fma_v1", 12615), "select": ("SelectF32_v1", 96), "add": ("I32Add_v1", 184), "eq": ("I32Eq_v1", 95),
    "le": ("I32Le_v1", 158), "to16": ("F32ToBf16Rn_v1", 173), "to32": ("Bf16ToF32_v1", 0), "const": (None, 0),
    "fconst": (None, 0), "flag": (None, 0)}


@dataclasses.dataclass
class Scalars(Family):
    """The scheduler's gates at even codes, and float32 gates at odd ones."""
    def code(self, op, param):
        if op in FLOATS:
            return 2 * (FLOATS.index(op) + ROOM * param) + 1
        return 2 * (CONTROL.index(op) + len(CONTROL) * param)

    def name(self, code):
        return FLOATS[code // 2 % ROOM] if code % 2 else CONTROL[code // 2 % len(CONTROL)]


def scalars(tags):
    return Scalars(1003, FLOATS, list(tags))


def number(x):
    """A float32 constant."""
    return gate("fconst", param=struct.unpack("<I", struct.pack("<f", x))[0])
