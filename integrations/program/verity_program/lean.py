"""Run programs in Lean. Build the runners with Lake in `experimental`: `lake build program-values serving-model serving-supplied`."""
import json, pathlib, subprocess, tempfile

import numpy as np

BUILT = pathlib.Path(__file__).parents[3] / "experimental/.lake/build/bin"


def lean(runner, program, cases, *after, before=(), limit=None, allowed=(0,)):
    """What a runner prints for a program file's bytes and these cases, one JSON value for each."""
    with tempfile.TemporaryDirectory() as d:
        files = [pathlib.Path(d, "program"), pathlib.Path(d, "cases")]
        files[0].write_bytes(program), files[1].write_text(json.dumps(cases))
        bound = f"ulimit -v {limit >> 10}; " if limit else ""  # so that a big one fails alone
        p = subprocess.run(["bash", "-c", f'ulimit -s "$(ulimit -H -s)"; {bound}exec "$@"', "-", BUILT / runner, *before, *files, *map(str, after)],
                           capture_output=True, text=True)
    assert p.returncode in allowed and len(p.stdout.splitlines()) == len(cases), f"exit {p.returncode}: {p.stderr[-300:]}"
    return [json.loads(line) for line in p.stdout.splitlines()]


def execute(program, cases, outputs, kind="words", **options):
    """A program's outputs on each list of inputs. `kind` is words, bits, or values for bits without the circuit."""
    return lean("program-values", program, cases, outputs, before=(kind,), **options)


def check(program, cases):
    """Core's execution and unrolling of a program against what a system had (`Serving/ModelRun.lean`)."""
    return lean("serving-model", program, cases, allowed=(0, 1))


def compare(program, tags, run, calls=(), **more):
    """A `verity_program.execution.Execution` against Lean's: its outputs, and the values at the edges of these calls. `more` adds to
    what is checked."""
    ports = [[[[tags.index(n), k] for n, k in c], [a, b]] for c, (a, b) in zip(calls, run.materialize(list(calls)), strict=True)]
    asked = {"inputs": run.inputs, "outputs": run.outputs, "advice": run.advice, "unknown": 0, "made": [], "ports": ports, **more}
    return check(program, [asked])[0] | {"asked": ports}


def exact(got):
    """Everything asked for is Lean's."""
    return not got["wrong"] and got["calls agree"] and not got["kernels that differ"] and got["unrolls to the same circuit"]


def apart(got, run):
    """How far the floats are from Lean's, of the outputs and of the kernel calls. Integers and flags have to be equal, and every
    call has to be in Lean's execution. For an integration whose compiler chooses its own rounding."""
    ours = {tuple(map(tuple, where)): ports for where, ports in got["asked"]}
    calls = [0.0]
    for where, ports in got["kernels that differ"]:
        assert ports is not None, f"no call at {where}"
        calls += [far(a, b) for a, b in zip(ports, ours[tuple(map(tuple, where))], strict=True)]
    return far(got["made"], run.outputs) if got["wrong"] else 0.0, max(calls)


def far(xs, ys):
    a, b = (np.array(v, np.uint32) for v in (xs, ys))
    assert a.shape == b.shape
    f, g = a.view(np.float32), b.view(np.float32)
    with np.errstate(all="ignore"):
        count = (np.minimum(a, b) < 1 << 20) & (np.abs(f - g) > 1e-5)  # a count or a flag, as no float here is so small
        return float(np.where(a == b, 0, np.where(count, np.inf, abs(f - g) / np.maximum(1, abs(g)))).max(initial=0))
