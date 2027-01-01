"""Run a translated program in Lean."""

import jax
import numpy as np
from verity_jax import derive, trace
from verity_program.count import measure
from verity_program.frontend import write
from verity_program.lean import execute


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
    (got,) = execute(write(family, defs), [words(args)], len(expected))
    assert got["gates"] == measure(family, defs)[0].total()
    return got["outputs"], expected


def floats(ws):
    return np.array(ws, np.uint32).view(np.float32)
