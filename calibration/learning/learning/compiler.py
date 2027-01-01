"""The reference dot product, as a program."""

from functools import lru_cache

from . import require

def imports():
    """Find the translator and the shared circuits without installing them."""
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    folders = ("integrations/program", "integrations/jax", "library/circuits", ".")
    paths = [str(root / p) for p in folders]
    sys.path[:0] = [p for p in paths if p not in sys.path]


@lru_cache(None)
def dot(k, dtype):
    """A program file and its Boolean gates. The inputs are k values, then k weights.

    Wires 2k to 4k - 1 are the BF16 inputs as FP32, and wire 4k is zero. Then come k fused multiply-adds, in order.
    """
    imports()
    from verity_program.count import measure, price
    from verity_program.frontend import Array, Wire, array, build, gate, scan, write
    from verity_program.gates import number, scalars

    require(dtype in ("bf16", "f32") and k > 0, "expected a BF16 or FP32 dot")
    family = scalars([])

    def main(x):
        if dtype == "bf16":
            x = scan(lambda s, a: (s, gate("to32", a)), (), x)[1]
        ((start, *_),) = x.wires.runs
        pairs = Array(k, array(2), Wire(x.wires.scope, ((start, 2, k, k, 1),)))
        total = scan(
            lambda acc, p: (gate("ffma", p[0], p[1], acc), ()), number(0.0), pairs
        )[0]
        return gate("to16", total) if dtype == "bf16" else total

    defs = build(family, main, array(2 * k))
    return write(family, defs), sum(price(measure(family, defs)[0]).values())


def mac(k, i):
    """The wire that term i's fused multiply-add makes in a BF16 dot."""
    require(0 <= i < k, "invalid term")
    return 4 * k + 1 + i
