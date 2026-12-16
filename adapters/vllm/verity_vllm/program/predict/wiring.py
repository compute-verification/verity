"""A step's wires as an epoch's description states them (`program.predict.epoch_circuit`), and what they expand to: the
step's units in the fold's order, each with its site and its operands' sources, as `check.match.recorded.Recorded.template`
writes them for the replayed step (its ``units``).

A unit is ``[definition, site, sources, count]``: ``count`` adjacent calls of the Definition ``definition`` (its id) at
``site``, call i's operand j read from ``sources[j]`` in the fold's vocabulary (`check.match.recorded._sources`).  A
segment states units step-generically:

- a unit's count or a number in a source, or a part of a Definition's id or of a site, may be ``$(e)`` (in decimal) or ``$h<w>(e)`` (in w hex digits): e
  an integer expression of ``+``, ``-``, ``*``, ``//``, integers and names, ``r`` the rank, ``p<i>`` the step's parameter
  i and ``a<i>`` the segment's argument i;
- a source ``["ring", own, n, world, merged]`` is a collective's operand at rank r: ``own`` (one source) at place r of the
  world's, every other rank's part ``["p", "peers_N", n, []]``, adjacent ones one part where ``merged``;
- a source ``["rows", back, parts, base, count]`` is ``parts`` results of consecutive calls, the first ``back`` calls back.

A wiring is a step's units as ``[segment, args]`` items: the segment's units with a<i> its args, each evaluated where the
item stands.  `expand` gives a step's units at a rank, adjacent equal units merged as the fold's template merges them,
and `digest` is what a step's units are held to by.
"""
from __future__ import annotations

import ast
import hashlib
import json
import operator
import re
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

__all__ = ["digest", "expand", "first_difference", "named"]

_TOKEN = re.compile(r"\$(h\d+)?\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}


def named(body: Any) -> str:
    """The name a wiring or a segment goes by: the SHA-256 of its canonical JSON."""
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def digest(units: Sequence[Any]) -> str:
    """What a step's units are held to by: the SHA-256 of their canonical JSON, as `Recorded.template` writes them."""
    return named(list(units))


@cache
def _parsed(text: str) -> ast.expr:
    tree = ast.parse(text, mode="eval").body

    def check(n: ast.expr) -> None:
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            check(n.left)
            check(n.right)
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            check(n.operand)
        elif not (isinstance(n, ast.Name) or isinstance(n, ast.Constant) and type(n.value) is int):
            raise ValueError(f"a wiring's expression holds integers, names and + - * // only: {text!r}")
    check(tree)
    return tree


def _value(n: ast.expr, scope: Mapping[str, int]) -> int:
    if isinstance(n, ast.BinOp):
        return _OPS[type(n.op)](_value(n.left, scope), _value(n.right, scope))
    if isinstance(n, ast.UnaryOp):
        return -_value(n.operand, scope)
    if isinstance(n, ast.Name):
        return scope[n.id]
    return int(n.value)  # type: ignore[attr-defined]


def _text(s: str, scope: Mapping[str, int]) -> str:
    def one(m: re.Match) -> str:
        v = _value(_parsed(m.group(2)), scope)
        return f"{v:0{int(m.group(1)[1:])}x}" if m.group(1) else str(v)
    return _TOKEN.sub(one, s)


def _number(x: Any, scope: Mapping[str, int]) -> Any:
    if isinstance(x, str) and x.startswith("$(") and x.endswith(")"):
        return _value(_parsed(x[2:-1]), scope)
    return x


def _source(s: list, scope: Mapping[str, int]) -> list[list]:
    head = s[0]
    if head == "ring":
        _, own, n, world, merged = s
        out: list[list] = []
        for place in range(int(world)):
            if place == scope["r"]:
                out += _source(own, scope)
            elif merged and out and out[-1][0] == "p":
                out[-1] = ["p", "peers_N", out[-1][2] + n, []]
            else:
                out.append(["p", "peers_N", n, []])
        return out
    if head == "rows":
        _, back, parts, base, count = (_number(x, scope) for x in s)
        return [["n", back - i, base, count, []] for i in range(parts)]
    return [[_number(x, scope) if not isinstance(x, list) else x for x in s]]


def _unit(u: list, scope: Mapping[str, int]) -> list:
    did, site, sources, count = u
    ops = []
    for op in sources:
        parts: list[list] = []
        for s in op:
            for p in _source(s, scope):
                if p == ["h"] and parts and parts[-1] == ["h"]:
                    continue
                parts.append(p)
        ops.append(parts)
    return [_text(did, scope), _text(site, scope), ops, _number(count, scope)]


def expand(wiring: Sequence[Sequence[Any]], segments: Mapping[str, Sequence[list]], params: Sequence[int],
           rank: int) -> list[list]:
    """A step's units at ``rank``: its ``wiring``'s items, each its segment's units (``segments``, by name) under the item's
    args, its numbers the step's ``params``; adjacent equal units merged."""
    base = {f"p{i}": int(v) for i, v in enumerate(params)} | {"r": int(rank)}
    out: list[list] = []
    for name, args in wiring:
        scope = base | {f"a{i}": int(_number(a, base)) for i, a in enumerate(args)}
        for u in segments[name]:
            x = _unit(u, scope)
            if out and out[-1][:3] == x[:3]:
                out[-1][3] += x[3]
            else:
                out.append(x)
    return out


def first_difference(stated: Sequence[list], folded: Sequence[list]) -> str | None:
    """Where the units a description states first part from the fold's: the call, and its Definition, its site or which
    operand's source differs; None where they agree."""
    def calls(units: Sequence[list]) -> list[tuple]:
        return [(u[0], u[1], json.dumps(u[2])) for u in units for _ in range(int(u[3]))]
    a, b = calls(stated), calls(folded)
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if x[0] != y[0]:
            return f"call {i}: the Definition {x[0]} where the fold has {y[0]} (at {y[1]})"
        if x[1] != y[1]:
            return f"call {i} ({x[0]}): the site {x[1]} where the fold has {y[1]}"
        xs, ys = json.loads(x[2]), json.loads(y[2])
        for j, (p, q) in enumerate(zip(xs, ys)):
            if p != q:
                return f"call {i} ({x[0]} at {x[1]}): operand {j}'s source {json.dumps(p)} where the fold has {json.dumps(q)}"
        return f"call {i} ({x[0]} at {x[1]}): {len(xs)} operands where the fold has {len(ys)}"
    if len(a) != len(b):
        return f"{len(a)} calls where the fold has {len(b)}"
    return None
