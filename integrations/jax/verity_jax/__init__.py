"""One JAX trace, two questions about it."""

import jax

from .structure import describe as analyze
from .structure import glue

__all__ = ["analyze", "derive", "glue", "trace"]


def trace(fn, *examples):
    """Capture a fixed-shape function, preserving nested calls and scans."""
    return jax.make_jaxpr(fn)(*examples)


def derive(graph):
    """Translate a supported trace into a Verity program: its family and definitions."""
    from .lower import program

    return program(graph)
