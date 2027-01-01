"""Translate every circuit that has a recorded AND count, and check it.

The recorded count is of Flock's lowering, which can add ANDs for commitments. So the AND count has to be the recorded one,
or else the circuit's own count of And gates (`own`). Circuits of at most LIMIT nodes also run in Lean on random inputs, and have to
give what the library's evaluator gives. Usage: library.py OUT.jsonl [SECONDS]. It continues an unfinished file, and prints
what is left. Each circuit gets SECONDS (default 60), so a slow one is named, never skipped silently.
"""

import json
import os
import multiprocessing as mp
import random
import runpy
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parents[3]
RUNNER = ROOT / "experimental/.lake/build/bin/program-values"
LIMIT, CASES = 150_000, 3
FORK = mp.get_context("fork")
sys.path[:0] = [
    str(ROOT / p)
    for p in (".", "library/circuits", "integrations/program", "tools/verity/circuit_check/src",
              "verity/protocols/proof/flock/prover/python")
]
sys.setrecursionlimit(100_000)


def bits(words, widths):
    return [w >> j & 1 for w, n in zip(words, widths, strict=True) for j in range(n)]


def nodes(defs):
    n = []
    for form, *f in defs:
        n.append(
            1 if form == "prim" else 0 if form == "ret" else n[f[0]] + n[f[2]] if form == "let"
            else n[f[1]] if form == "annotate" else f[0] * n[f[1]]
        )
    return n[-1]


def circuit(name):
    """The library circuit of this name. Some are only made on demand, so this looks where each kind is made."""
    from circuit_check import sidecars, targets
    from verity.circuits.codec import lookup_primitive
    from verity.circuits.defs import REGISTRY, CompositeDefinition, bind
    from verity.circuits.program import boolean_body

    def primitive():
        return lookup_primitive(REGISTRY, name)

    def body():  # version 2 of a word operation is what its version 1 stands for
        return boolean_body(lookup_primitive(REGISTRY, name.removesuffix("_v2") + "_v1"))

    def beside():  # a file of examples next to the circuit makes it
        many = name.startswith(("TemplateInstances", "TemplatePopulations", "WiredPopulations"))
        for files in sidecars.discover().values():
            if many and "py" in files and "_population_roots" in files["py"].read_text():
                for fn in runpy.run_path(str(files["py"]))["_population_roots"]():
                    if fn.id == name:
                        return fn
            if "py" in files and "json" in files and json.dumps(name) in files["json"].read_text():
                return targets.sidecar_targets(str(files["py"]))[0][name]
        raise KeyError(name)
    first = None
    for find in (lambda: targets.definition(name), primitive, *([body] if name.endswith("_v2") else []), beside):
        try:
            fn = find()
            fn = bind(fn) if isinstance(fn, CompositeDefinition) else fn
            assert fn.id == name or find is not body, fn.id
            return fn
        except (LookupError, TypeError) as e:
            first = first or e
    raise first


def check(name, recorded):
    from verity.circuits.evaluation import evaluate
    from verity_program import library
    from verity_program.count import measure
    from verity_program.frontend import write

    fn = circuit(name)
    family, defs = library.translate(fn)
    data, (gates, _), size = write(family, defs), measure(family, defs), nodes(defs)
    row = dict(ands=gates["and"], gates=sum(gates.values()), nodes=size, bytes=len(data))
    row["count"] = row["ands"] == recorded
    if not row["count"]:
        from verity.circuits.boolean import is_boolean
        from verity.circuits.evaluation.bits import compile as compile_bits
        from verity.circuits.program import boolean_body

        row["own"] = row["ands"] == compile_bits(fn if is_boolean(fn) else boolean_body(fn)).counts["and"]
    if size > LIMIT:
        return row
    params, result = fn.signature()
    given = [w for _, t in params for w in t.leaf_widths()]
    made = result.leaf_widths()
    rng = random.Random(name)
    xs = [[rng.getrandbits(w) for w in given] for _ in range(CASES)]
    try:
        want = [bits(evaluate(fn, x), made) for x in xs]
    except Exception as e:  # the reference refuses inputs outside its domain
        return row | dict(domain=f"{type(e).__name__}: {e}"[:120])
    with tempfile.TemporaryDirectory() as d:
        Path(d, "p").write_bytes(data)
        Path(d, "x").write_text(json.dumps([bits(x, given) for x in xs]))
        p = subprocess.run(
            [RUNNER, "bits", d + "/p", d + "/x", str(sum(made))], capture_output=True, text=True
        )
    if p.returncode:
        return row | dict(error=p.stderr[:200] or f"exit {p.returncode}")
    got = [json.loads(line) for line in p.stdout.splitlines()]
    return row | dict(values=[g["outputs"] for g in got] == want and got[0]["gates"] == size)


def work(jobs, out, seconds):
    def late(*_):
        raise TimeoutError("out of time")

    signal.signal(signal.SIGALRM, late)
    for name, recorded in iter(jobs.get, None):
        start = time.time()
        signal.alarm(seconds)
        try:
            row = check(name, recorded)
        except (Exception, RecursionError) as e:
            row = dict(error=f"{type(e).__name__}: {e}"[:200])
        signal.alarm(0)
        out.put(dict(id=name, seconds=round(time.time() - start, 1), **row))


def main(path, seconds=60):
    import gc
    import warnings

    from circuit_check import sidecars, targets

    warnings.simplefilter("ignore")
    targets.load_registries()
    targets.preload()
    targets.suite = dict  # building the whole catalog takes too long: an id only the catalog makes is named as not found
    gc.freeze()
    path = Path(path)
    pins = {k: v["and"] for k, v in sidecars.load_pins()["definitions"].items() if "and" in v}
    done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
    left = sorted((n, k) for k, n in pins.items() if k not in done)
    jobs, out = FORK.Queue(), FORK.Queue()
    workers = [FORK.Process(target=work, args=(jobs, out, int(seconds))) for _ in range(int(os.environ.get("WORKERS", 3)))]
    for n, k in left:
        jobs.put((k, n))
    for w in workers:
        jobs.put(None)
        w.start()
    with path.open("a") as f:
        for _ in left:
            while True:
                try:
                    row = out.get(timeout=5)
                    break
                except Exception:
                    assert any(w.is_alive() for w in workers), "the workers died"
            f.write(json.dumps(row) + "\n")
            f.flush()
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    print(len(pins), "recorded,", Counter(
        "error" if "error" in r else ("count " + ("same" if r["count"] else "DIFFERS")) + (
            ", values same" if r.get("values") else ", values DIFFER" if "values" in r else ", not run") for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
