"""The constructions' programs, used as they are. `experimental/evidence/serving/Serving/Supplied.lean` saves them. Here each of their gates gets one of
ours: the read runs on 16-bit words, as they have it, and the multiply on float32 numbers."""
import functools, pathlib, subprocess, tempfile
from verity_program import frontend
from verity_program.frontend import array, named

LEAN = pathlib.Path(__file__).parents[4] / "experimental/.lake/build/bin/serving-supplied"
CALLS = ["forced read", "product entry", "digest entry"]  # the names behind their tags
WORDS = [("const", 0), ("add16", 0), ("sub16", 0), ("mul16", 0)]
FLOATS = [("fconst", 0), ("fadd", 0), ("fsub", 0), ("fmul", 0)]


@functools.cache
def saved(kind, k, n):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([LEAN, kind, str(k), str(n), f"{d}/program.bin"], check=True)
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
