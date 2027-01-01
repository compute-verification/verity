"""Run a translated program in Lean. `lake build program-values` in `experimental` makes the runner."""

import json
import subprocess
import tempfile
from pathlib import Path

import jax
import numpy as np
from verity_jax import derive, trace
from verity_program.count import measure
from verity_program.frontend import write

RUNNER = Path(__file__).parents[3] / "experimental/.lake/build/bin/program-values"


def words(tree):
    """Float32 bit patterns, counts and flags, in JAX's order."""
    return [
        w
        for x in map(np.asarray, jax.tree.leaves(tree))
        for w in (x if x.dtype == bool else x.view(np.uint32)).flatten().tolist()
    ]


def run(fn, *args):
    """The outputs of the program and of JAX, as words. The gate count has to be the one read off the definitions."""
    family, defs = derive(trace(fn, *args))
    expected = [int(w) for w in words(fn(*args))]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "p").write_bytes(write(family, defs))
        Path(d, "x").write_text(json.dumps([words(args)]))
        p = subprocess.run(
            [RUNNER, "words", d + "/p", d + "/x", str(len(expected))],
            capture_output=True,
            text=True,
        )
    assert not p.returncode, p.stderr
    got = json.loads(p.stdout)
    assert got["gates"] == measure(family, defs)[0].total()
    return got["outputs"], expected


def floats(ws):
    return np.array(ws, np.uint32).view(np.float32)
