"""Check that a program turned into bits gives what the program on numbers gives when Lean runs it.

Each operation runs alone on random and awkward inputs. Then one program puts them together, with a loop, a branch and views.
`bitrun.py` runs the bits, and Lean runs them too on one input of each but tanh.

The C library's exp, log and tanh, which Lean uses, are not always the nearest float32. The circuits' are, so those may differ from
Lean's by a step or two where the circuit is right. Usage: lowered.py [OPERATION ...]
"""
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[3]
RUNNER = ROOT / "experimental/.lake/build/bin/program-values"
sys.path[:0] = [str(ROOT / p) for p in (".", "library/circuits", "integrations/program")]
from bitrun import evaluate  # noqa: E402
from verity_program import gates, lower  # noqa: E402
from verity_program.frontend import Array, Wire, array, build, gate, join, loop, named, scan, when, write  # noqa: E402


def run(mode, family, defs, cases, outputs):
    with tempfile.TemporaryDirectory() as d:
        Path(d, "p").write_bytes(write(family, defs))
        Path(d, "x").write_text(json.dumps(cases))
        p = subprocess.run(["bash", "-c", 'ulimit -s unlimited; exec "$@"', "run", RUNNER, mode, d + "/p", d + "/x", str(outputs)],
                           capture_output=True, text=True)
    assert not p.returncode, f"exit {p.returncode}: {p.stderr[:300]}"
    return [json.loads(line)["outputs"] for line in p.stdout.splitlines()]


def both(f, kind, cases, *shapes, check=True):
    """What a program gives on numbers, and on bits. `kind` is the type of its inputs."""
    family = gates.scalars()
    defs = build(family, f, *shapes)
    low, lowered, out = lower.lower(family, defs, kind)
    widths = [w for n, w in kind for _ in range(n)]
    want = run("words", family, defs, [[bool(x) if w == 1 else x for x, w in zip(c, widths)] for c in cases], lower.count(out))
    given = [[x >> j & 1 for x, w in zip(c, widths) for j in range(w)] for c in cases]
    bits = evaluate(lowered, given)
    few = [len(given) - 1]
    if check:
        assert run("bits", low, lowered, [given[i] for i in few], lower.bits(out)) == [bits[i] for i in few], "the evaluators disagree"
    got = []
    for row in bits:
        at, values = 0, []
        for n, w in out:
            for _ in range(n):
                values.append(sum(b << j for j, b in enumerate(row[at:at + w])))
                at += w
        got.append(values)
    return want, got


number = lambda x: struct.unpack("<I", struct.pack("<f", x))[0]
AWKWARD = [0, 1 << 31, number(1.0), number(-1.0), 0x7F800000, 0xFF800000, 1, 0x7FFFFF, 0x800000, 0x7F7FFFFF, number(0.5), number(88.7), number(-103.9)]
NAN = lambda x: x & 0x7F800000 == 0x7F800000 and x & 0x7FFFFF
COUNTS = [0, 1, 2, 31, 32, 33, 2 ** 20, 2 ** 31 - 1]
F, W = 1, 32


def ordinary(rng):
    return number(rng.choice((-1, 1)) * 2.0 ** rng.uniform(-6, 6))


def operations(rng, n=150):
    floats = {"fadd": 2, "fsub": 2, "fmul": 2, "fdiv": 2, "fsqrt": 1, "fexp": 1, "fneg": 1, "fmax": 2, "flt": 2, "ffma": 3, "to16": 1,
              "flog": 1, "ftanh": 1}
    for op, k in floats.items():
        cases = [[rng.choice(AWKWARD) for _ in range(k)] for _ in range(n // 3)] + [[ordinary(rng) for _ in range(k)] for _ in range(n)]
        yield op, 0, ((k, W),), cases
    count = lambda: rng.choice(COUNTS) if rng.random() < .4 else rng.randrange(200)
    for op in ("sub", "min", "lt", "le", "eq", "add"):
        yield op, 0, ((2, W),), [[count() // 2, count() // 2] for _ in range(n)]
    for k in (1, 3, 16, 32, 100):
        yield "ceilDiv", k, ((1, W),), [[count() // 2] for _ in range(40)]
    for k in (0, 5):
        yield "bit", k, ((1, W),), [[count()] for _ in range(40)]
    yield "to32", 0, ((1, W),), [[rng.randrange(65536)] for _ in range(40)]
    yield "and", 0, ((2, F),), [[a, b] for a in (0, 1) for b in (0, 1)]
    yield "eq", 0, ((1, F), (1, W)), [[a, b] for a in (0, 1) for b in (0, 1, 2)]
    yield "select", 0, ((1, F), (2, W)), [[rng.randrange(2), rng.getrandbits(32), rng.getrandbits(32)] for _ in range(40)]
    yield "select", 0, ((3, F),), [[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    yield "const", 0xDEADBEEF, ((1, W),), [[5]]
    yield "fconst", number(3.5), ((1, W),), [[5]]
    yield "flag", 1, ((1, W),), [[5]]


@named("mixed")
def mixed(table, flags, limit):
    """Rows of numbers beside flags, a counter that starts as a flag, a transpose, and a branch in a loop."""
    zero, step = gate("flag", param=0), gate("const", param=3)

    def each(s, x):
        total, flag = s
        row, own = x[:4], x[4]
        total = when(own, lambda s: (gate("add", s[0], s[1]), s[1]), (total, step_in(row)))[0]
        return (total, gate("lt", total, x[5])), (total, own, row[3], row[0])

    def step_in(row):
        return gate("add", row[1], row[2])
    turned = Array(12, 1, Wire(table.wires.scope, ((table.wires.runs[0][0], 3, 4, 4, 1),)))  # columns first
    items = Array(3, array(6), join([w for i in range(3) for w in (turned[4 * i:4 * i + 4].wires, flags[i], limit)]))
    state, out = scan(each, (zero, zero), items)
    last = loop(2, lambda s: (gate("add", s[0], s[1]), s[1]), (state[0], step))[0]
    return Array(38, 1, join([turned.wires, turned.wires, out.wires, last, state[1]]))  # the runner wants one flat list


def nearest(op, x):
    """The float32 nearest to the true result, from a double."""
    x = struct.unpack("<f", struct.pack("<I", x))[0]
    return number({"fexp": math.exp, "flog": math.log, "ftanh": math.tanh}[op](x))


def main(*only):
    rng, bad = random.Random(1), 0
    for op, param, kind, cases in operations(rng):
        if only and op not in only:
            continue
        n = lower.count(kind)
        nullary = op in ("const", "fconst", "flag")
        want, got = both(lambda x: gate(op, *(() if nullary else x), param=param), kind, cases, array(n),
                         check=op != "ftanh")  # Lean needs more than 10 GB for its circuit
        wrong = [(c, w, g) for c, w, g in zip(cases, want, got) if w != g]
        real = [x for x in wrong if not (NAN(x[1][0]) and NAN(x[2][0]))] if op[0] == "f" else wrong
        if op in ("fexp", "flog", "ftanh"):
            rounded = [x for x in real if abs(x[1][0] - x[2][0]) <= 2 and x[2][0] == nearest(op, x[0][0])]
            real = [x for x in real if x not in rounded]
            print(f"     {op}: the C library misses the nearest on {len(rounded)} inputs, and the circuit is right")
        print("ok  " if not real and op in ("fexp", "flog", "ftanh") or not wrong else "nan " if not real else "DIFF", op, param, f"{len(real)} of {len(cases)} differ, {len(wrong) - len(real)} NaNs of another pattern",
              [[hex(v) for v in (*c, *w, *g)] for c, w, g in real[:3]])
        bad += len(real)
    if only and "mixed" not in only:
        return bad
    kind = ((12, W), (3, F), (1, W))
    cases = [[rng.randrange(50) for _ in range(12)] + [rng.randrange(2) for _ in range(3)] + [rng.randrange(150)] for _ in range(20)]
    want, got = both(lambda x: mixed(x[:12], x[12:15], x[15]), kind, cases, array(16))
    print("ok  " if want == got else "DIFF", "mixed", want[0], got[0])
    return bad + (want != got)


if __name__ == "__main__":
    sys.exit(bool(main(*sys.argv[1:])))
