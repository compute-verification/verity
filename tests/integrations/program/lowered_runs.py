"""Check recorded vLLM runs on their programs turned into bits. Usage: lowered_runs.py [RUN ...]

The scheduler, the loops, the branches and the wiring run on bits. A named float operation is computed as a number, because running all
its gates in Python takes too long. `lowered.py` checks the circuit of each operation.
"""
import math
import sys
import time

import numpy as np

import bitrun
import lowered
from verity_program import frontend, gates, lower

SERVING = lowered.ROOT / "experimental/evidence/serving"
sys.path.insert(0, str(SERVING))
RUNS = "tiny", "sampled", "cut", "penalized", "logprobs", "min_p", "parallel", "bf16", "processed", "spec", "prefix"
f32 = np.float32


def number(x):
    return np.array(int(x), np.uint32).view(f32)


def word(x):
    return int(np.array(x, f32).view(np.uint32))


def rounded(f):
    def g(x):
        x = float(x)
        try:
            return f(x)
        except OverflowError:
            return math.inf
        except ValueError:
            return -math.inf if x == 0 else math.nan
    return g


def fused(x, y, z):
    """Rounded once: exact when all three are finite."""
    from fractions import Fraction
    if not all(map(np.isfinite, (x, y, z))) or not float(x) * float(y) + float(z):
        return f32(float(x) * float(y) + float(z))
    exact = Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))
    near = f32(float(exact))
    options = [near, np.nextafter(near, f32(np.inf)), np.nextafter(near, f32(-np.inf))]
    return min((o for o in options if np.isfinite(o)), key=lambda o: (abs(Fraction(float(o)) - exact), word(o) & 1), default=near)


FLOATS = {
    "fadd": lambda x, y: x + y, "fsub": lambda x, y: x - y, "fmul": lambda x, y: x * y, "fdiv": lambda x, y: x / y,
    "fsqrt": np.sqrt, "fexp": rounded(math.exp), "flog": rounded(math.log), "ftanh": rounded(math.tanh), "ffma": fused,
}


def as_words(f):
    """An operation on numbers, as one on 32 bits each, for a single case."""
    weights = 1 << np.arange(32, dtype=np.uint64)

    def g(x):
        args = [number((row & np.uint64(1)) @ weights) for row in x[:, 0].reshape(-1, 32)]
        with np.errstate(all="ignore"):
            out = word(f(*args))
        return (np.uint64(out) >> np.arange(32, dtype=np.uint64) & np.uint64(1))[:, None]
    return g


WORDS = {name: as_words(f) for name, f in FLOATS.items()}


def check(name):
    import case
    from check import weights
    run = case.recorded(name)
    c = case.with_model(run, weights(name))
    family, defs = gates.scalars(), frontend.read((SERVING / f"recorded/{name}.bin").read_bytes())[1]
    family.tags = Tags()
    flags, start = case.room(run) * run["requests"], time.time()
    kind = ((len(c["inputs"]) - flags, 32), (flags, 1))
    low, made, out = lower.lower(family, defs, kind)
    size, took, start = len(frontend.write(low, made)), time.time() - start, time.time()
    x = [int(v) >> j & 1 for v, w in zip(c["inputs"], [32] * kind[0][0] + [1] * flags) for j in range(w)]
    got = bitrun.Run(made, low.tags, WORDS, 1)(len(made) - 1, np.array(x, np.uint64)[:, None])[:, 0] & np.uint64(1)
    values, at = [], 0
    for n, w in out:
        for _ in range(n):
            values.append(sum(int(b) << j for j, b in enumerate(got[at:at + w])))
            at += w
    wrong = sum(a != int(b) for a, b in zip(values, c["outputs"], strict=True))
    print("ok  " if not wrong else "DIFF", name, f"{wrong} of {len(values)} outputs differ, {size} bytes on bits,",
          f"{took:.0f} s to lower, {time.time() - start:.0f} s to run", flush=True)
    return wrong


class Tags(list):
    """The saved names are numbers."""
    def __getitem__(self, i):
        return f"call {i}"


if __name__ == "__main__":
    sys.exit(bool(sum([check(n) for n in sys.argv[1:] or RUNS])))
