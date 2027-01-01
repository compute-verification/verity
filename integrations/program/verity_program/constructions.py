"""Accounting's kernels, for any integration: each one's program, and the same on arrays (`*_on_arrays`), which an integration runs or
checks a faster kernel of its own against. Only these pairs are two descriptions of one thing. What is built from the
kernels is traced.

`read` and `multiply` are the constructions' own, which `experimental/evidence/serving/Serving/Supplied.lean` saves. Here
each of their gates gets one of ours: the read runs on 16-bit words, as they have it, and the multiply on float32 numbers.
`masks` is a stand-in: its generator has 16 bits of state.
"""
import functools, pathlib, subprocess, tempfile
import numpy as np
from . import frontend
from .frontend import Array, Wire, array, gate, named, scan_with
from .gates import number
from .lean import BUILT

ROWS = 16  # a read's block is this many rows and columns of 16-bit words
CALLS = ["forced read", "product entry", "digest entry"]  # the names behind their tags
WORDS = [("const", 0), ("add16", 0), ("sub16", 0), ("mul16", 0)]
FLOATS = [("fconst", 0), ("fadd", 0), ("fsub", 0), ("fmul", 0)]


@functools.cache
def saved(kind, k, n):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([BUILT / "serving-supplied", kind, str(k), str(n), f"{d}/program.bin"], check=True)
        family, defs = frontend.read(pathlib.Path(d, "program.bin").read_bytes())
    assert family == 16
    return defs


@named("forced read")
def read(key, encoded, challenge):
    """Decode a block, and answer the challenge on its encoding."""
    k, n = len(challenge), len(key) // len(challenge)
    return frontend.call(saved("read", k, n), (key, encoded, challenge), ("record", tuple, (array(k * n), array(n))), WORDS, CALLS)


@named("forced matmul")
def multiply(left, right, a, b):
    """A row times a matrix: masked by `left` and `right`, multiplied, unmasked. Gives the product and the masked one."""
    k, n = len(a), len(b) // len(a)
    return frontend.call(saved("product", k, n), (left, right, a, b), array(2 * n), FLOATS, CALLS)


A, C, BASE = 25173, 13849, 0x3F80  # a generator of 16-bit words, and the bfloat16 one
ROW = 64


def masks(salt, tweak, n):
    """n float32 numbers from -1/2 to 1/2, from a step's salt and a layer's tweak."""
    times = lambda n: Array(n, ("record", tuple, ()), Wire(None, ()))

    def one(shared, word, _):
        a, c, base, middle = shared
        word = gate("add16", gate("mul16", word, a), c)
        return word, gate("fsub", gate("to32", gate("add16", base, gate("ceilDiv", word, param=512))), middle)

    def row(shared, word, _):  # Lean looks up a long loop's values through every earlier step, so it is cut in rows
        return scan_with(one, shared, word, times(ROW))

    @named("masks")
    def body(salt, tweak):
        shared = *(gate("const", param=v) for v in (A, C, BASE)), number(1.5)
        made = scan_with(row, shared, gate("add16", salt, tweak), times(-(-n // ROW)))[1]
        return Array(made.count * ROW, 1, made.wires)[:n]
    return body(salt, tweak)


def read_on_arrays(key, encoded, challenge):
    """A weight's words, and the receipt of each block of its encoding. The last block is filled with zeros."""
    key, encoded, challenge = (np.asarray(a).astype(np.uint16) for a in (key, encoded, challenge))
    blocks = np.pad(encoded.ravel(), (0, -encoded.size % ROWS ** 2)).reshape(-1, ROWS, ROWS)
    return key - encoded, (challenge[None, :, None] * blocks).sum(1, dtype=np.uint16)


def masks_on_arrays(salt, tweak, n):
    word, out = (int(salt) + int(tweak)) % (1 << 16), np.empty(n, np.uint32)
    for i in range(n):
        word = (word * A + C) % (1 << 16)
        out[i] = BASE + -(-word // 512) << 16
    return out.view(np.float32) - np.float32(1.5)


def multiply_on_arrays(left, right, a, b):
    """Rows times a matrix, in float32."""
    def times(a, b):  # each sum starts at zero and runs from the first entry, and every product is rounded
        out = np.zeros((len(a), b.shape[1]), np.float32)
        for i in range(len(b)):
            out = out + a[:, i:i + 1] * b[i]
        return out
    left, right, a, b = (np.asarray(x, np.float32) for x in (left, right, a, b))
    masked = b + right
    checked = times(a + left, masked)
    return checked - (times(a, right) + times(left[None], masked)), checked
