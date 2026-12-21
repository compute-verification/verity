"""One JAX trace, two questions about it."""

import jax

from .structure import describe as analyze
from .structure import glue

__all__ = ["analyze", "derive", "glue", "trace"]


def trace(fn, *examples):
    """Capture a fixed-shape function, preserving nested calls and scans."""
    return jax.make_jaxpr(fn)(*examples)


def derive(graph, *, theta=()):
    """Lower a supported trace to a Verity reference Program. theta indexes flat input leaves."""
    from .lower import program

    return program(graph, theta)
