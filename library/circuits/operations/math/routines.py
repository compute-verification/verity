"""A scalar function as one Definition, its statics picking the code that computes it (`routine`, and the function's own).

``table(S)`` gives the routine at the bindings S in one of three forms, each lowering as the circuit it names:

    build(f)   f(C, S, *elements), traced; a lowering runs f                     (`trace.definition`'s form)
    gates(f)   f(S) a builder (C, *elements), traced; a lowering reads its gates  (`elementwise.specialized`'s form)
    body(f)    f(B, S, *colls), a composite body over inner Calls, each lowered as itself

One Definition holds either build forms or gates forms (a lowering runs a Definition's builder wherever it has one), with
body forms beside either."""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import Callable

from verity.circuits.boolean.trace import Traced, emit, trace
from verity.circuits.defs import CompositeDefinition

__all__ = ["body", "build", "choose", "gates", "routines"]


def build(f: Callable):
    return ("build", f)


def gates(f: Callable):
    return ("gates", f)


def body(f: Callable):
    return ("body", f)


def choose(S, static: str, table: dict):
    """``table[S.<static>]``, refusing a value it lacks."""
    value = getattr(S, static)
    if value not in table:
        raise ValueError(f"{static}={value!r}: one of {sorted(table, key=repr)}")
    return table[value]


def routines(name: str, statics: tuple[str, ...], signature: Callable, table: Callable, doc: str, *,
             builder: bool = True, version: int = 1) -> CompositeDefinition:
    """The Definition ``name_v{version}{statics}``; ``table(S)`` its routine at S. With ``builder`` its routines are build or body
    forms and a lowering runs the build forms' builders; without, gates or body forms."""

    def types(S):
        params, ret = signature(S)
        return [t for _, t in params], ret

    def form(S):
        kind, f = table(S)
        if kind != "body" and (kind == "build") != builder:
            raise TypeError(f"{name}: a {kind} routine in a Definition of {'build' if builder else 'gates'} routines")
        return kind, f

    @lru_cache(maxsize=None)
    def traced(key: tuple) -> Traced:
        S = SimpleNamespace(**dict(zip(statics, key)))
        kind, f = form(S)
        return trace(f(S) if kind == "gates" else lambda C, *e: f(C, S, *e), *types(S))

    def body_(B, S, *colls):
        kind, f = form(S)
        if kind == "body":
            return f(B, S, *colls)
        return emit(traced(tuple(getattr(S, k) for k in statics)), *types(S), B, *colls)

    d = CompositeDefinition(name, version, statics, signature, body_, doc=doc, conformance="exact-model-tested")
    d.traced = lambda *key: traced(tuple(key))  # type: ignore[attr-defined]
    if builder:
        def build_(C, S, *elements):
            return form(S)[1](C, S, *elements)
        d.build = build_ if statics else (lambda C, *e: build_(C, SimpleNamespace(), *e))  # type: ignore[attr-defined]
    return d
