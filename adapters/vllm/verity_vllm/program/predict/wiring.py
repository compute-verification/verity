"""A step's wires as an epoch's description states them (`program.predict.epoch_circuit`), and what they expand to: the
step's units in the fold's order, each with its site and its operands' sources, as `check.match.recorded.Recorded.template`
writes them for the replayed step (its ``units``).

A unit is ``[definition, site, sources, count]``: ``count`` adjacent calls of the Definition ``definition`` (its id) at
``site``, call i's operand j read from ``sources[j]`` in the fold's vocabulary (`check.match.recorded._sources`).  A
segment states units step-generically:

- a unit's count or a number in a source, or a part of a Definition's id or of a site, may be ``$(e)`` (in decimal) or ``$h<w>(e)`` (in w hex digits): e
  an integer expression of ``+``, ``-``, ``*``, ``//``, ``%``, one comparison (1 where it holds, else 0), integers, names
  and the functions `FUNCTIONS`, ``r`` the rank, ``p<i>`` the step's parameter i, ``a<i>`` the segment's argument i and
  each enclosing ``each``'s name;
- a unit of count 0 is none, and a source of no leaves (a call's result or the registered values) is none;
- a call's result read as one leaf has no shape, as the fold reads one leaf;
- a source ``["ring", own, n, world, merged]`` is a collective's operand at rank r: ``own`` (one source) at place r of the
  world's, every other rank's part ``["p", "peers_N", n, []]``, adjacent ones one part where ``merged``;
- a source ``["rows", back, parts, base, count]`` is ``parts`` results of consecutive calls, the first ``back`` calls back;
- a source ``["each", name, n, sources]`` is ``sources`` (each one source) n times, ``name`` 0 to n - 1;
- an operand of more than `SOURCES` sources is its first and its last `SOURCES` // 2 with ``["more"]`` between them, as the
  fold describes it;
- in place of a unit, ``["each", name, n, units]`` is ``units`` n times, ``name`` 0 to n - 1, and ``["if", e, units,
  others]`` is ``units`` where e is not 0 and ``others`` where it is.

A wiring is a step's units as ``[segment, args]`` items: the segment's units with a<i> its args (each a number or an
expression of the step's parameters), each evaluated where the item stands.  `expand` gives a step's units at a rank,
adjacent equal units merged as the fold's template merges them, and `digest` is what a step's units are held to by.
"""
from __future__ import annotations

import ast
import hashlib
import json
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import Any

__all__ = ["FUNCTIONS", "SOURCES", "digest", "expand", "first_difference", "named"]

#: an operand of more sources is described by its first and last SOURCES // 2 (`check.match.recorded.SOURCES`)
SOURCES = 32
_TOKEN = re.compile(r"\$(h\d+)?\(([^()]*(?:\([^()]*(?:\([^()]*\)[^()]*)*\)[^()]*)*)\)")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq,
            ast.NotEq: operator.ne}


def _switches(N: int, K: int) -> int:
    from verity_vllm.definitions.registry.dsa_topk_mask import butterfly_switches
    return int(butterfly_switches(N, K))


#: the functions an expression may call: ``sw(N, K)`` is the concentrator's settings bits over N keys for K (`dsa_topk_mask`)
FUNCTIONS: dict[str, Callable[..., int]] = {"min": min, "max": max, "sw": cache(_switches)}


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
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _COMPARE:
            check(n.left)
            check(n.comparators[0])
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCTIONS and not n.keywords:
            for a in n.args:
                check(a)
        elif not (isinstance(n, ast.Name) or isinstance(n, ast.Constant) and type(n.value) is int):
            raise ValueError(f"a wiring's expression holds integers, names, + - * // %, one comparison and {sorted(FUNCTIONS)} only: {text!r}")
    check(tree)
    return tree


def _value(n: ast.expr, scope: Mapping[str, int]) -> int:
    if isinstance(n, ast.BinOp):
        return _OPS[type(n.op)](_value(n.left, scope), _value(n.right, scope))
    if isinstance(n, ast.UnaryOp):
        return -_value(n.operand, scope)
    if isinstance(n, ast.Compare):
        return int(_COMPARE[type(n.ops[0])](_value(n.left, scope), _value(n.comparators[0], scope)))
    if isinstance(n, ast.Call):
        return FUNCTIONS[n.func.id](*(_value(a, scope) for a in n.args))  # type: ignore[attr-defined]
    if isinstance(n, ast.Name):
        return scope[n.id]
    return int(n.value)  # type: ignore[attr-defined]


def _text(s: str, scope: Mapping[str, int]) -> str:
    if "$" not in s:
        return s

    def one(m: re.Match) -> str:
        v = _value(_parsed(m.group(2)), scope)
        return f"{v:0{int(m.group(1)[1:])}x}" if m.group(1) else str(v)
    return _TOKEN.sub(one, s)


def _number(x: Any, scope: Mapping[str, int]) -> Any:
    if isinstance(x, str) and x.startswith("$(") and x.endswith(")"):
        return _value(_parsed(x[2:-1]), scope)
    return x


class _Run:
    """``n`` results of consecutive calls, the first ``back`` calls back, ``count`` leaves from ``base`` each."""
    __slots__ = ("back", "n", "base", "count")

    def __init__(self, back: int, n: int, base: int, count: int) -> None:
        self.back, self.n, self.base, self.count = back, n, base, count

    def at(self, i: int) -> list:
        return ["n", self.back - i, self.base, self.count, []]


class _Each:
    """``body``'s sources (each one source) ``times`` times, ``name`` 0 to ``times`` - 1, stated only where read."""
    __slots__ = ("body", "name", "n", "scope", "whole")

    def __init__(self, body: Sequence[list], name: str, times: int, scope: Mapping[str, int], whole: bool) -> None:
        self.body, self.name, self.n, self.scope, self.whole = body, name, times * len(body), scope, whole

    def at(self, i: int) -> list:
        j, k = divmod(i, len(self.body))
        got = _source(self.body[k], {**self.scope, self.name: j}, self.whole)
        if len(got) != 1 or not isinstance(got[0], list):
            raise ValueError(f"a source repeated by each is one source: {self.body[k]!r}")
        return got[0]


def _flat(parts: Sequence[Any]) -> list[Any]:
    return [x for p in parts for x in ((p.at(i) for i in range(p.n)) if isinstance(p, (_Run, _Each)) else (p,))]


def _source(s: list, scope: Mapping[str, int], whole: bool = False) -> list[Any]:
    head = s[0]
    if head == "ring":
        _, own, n, world, merged = s
        out: list[Any] = []
        for place in range(int(world)):
            if place == scope["r"]:
                out += _source(own, scope, whole)
            elif whole:
                out += [["peer", place, x] for x in _flat(_source(own, {**scope, "r": place}, True))]
            elif merged and out and isinstance(out[-1], list) and out[-1][0] == "p":
                out[-1] = ["p", "peers_N", out[-1][2] + n, []]
            else:
                out.append(["p", "peers_N", n, []])
        return out
    if head == "rows":
        _, back, parts, base, count = (_number(x, scope) for x in s)
        return [_Run(back, parts, base, count)] if parts and count else []
    if head == "each":
        _, name, n, body = s
        times = int(_number(n, scope))
        return [_Each(body, name, times, scope, whole)] if times and body else []
    got = [_number(x, scope) if not isinstance(x, list) else x for x in s]
    if head == "n" and got[3] == 0 or head == "w" and got[2] == 0:
        return []
    if head == "n" and got[3] == 1 and len(got[4]) == 3 and got[4][0] == 1:
        got[4] = []
    return [got]


def _operand(op: Sequence[list], scope: Mapping[str, int], whole: bool) -> list[list]:
    parts: list[Any] = []
    size = 0
    for s in op:
        for p in _source(s, scope, whole):
            if isinstance(p, (_Run, _Each)):
                parts.append(p)
                size += p.n
            elif not (p == ["h"] and parts and parts[-1] == ["h"]):
                parts.append(p)
                size += 1
    if size <= SOURCES or whole:
        return _flat(parts)

    def ends(items: Sequence[Any], want: int, last: bool) -> list[list]:
        out: list[list] = []
        for p in (reversed(items) if last else items):
            if isinstance(p, (_Run, _Each)):
                idx = range(p.n - 1, max(-1, p.n - 1 - (want - len(out))), -1) if last else range(min(p.n, want - len(out)))
                out += [p.at(i) for i in idx]
            else:
                out.append(p)
            if len(out) >= want:
                break
        return out[::-1] if last else out
    half = SOURCES // 2
    return [*ends(parts, half, False), ["more"], *ends(parts, half, True)]


def _unit(u: list, scope: Mapping[str, int], whole: bool) -> list | None:
    did, site, sources, count = u
    n = _number(count, scope)
    if not n:
        return None
    return [_text(did, scope), _text(site, scope), [_operand(op, scope, whole) for op in sources], n]


def _units(units: Sequence[list], scope: dict[str, int], out: list[list], whole: bool) -> None:
    for u in units:
        if u[0] == "each":
            _, name, n, body = u
            for i in range(int(_number(n, scope))):
                _units(body, {**scope, name: i}, out, whole)
            continue
        if u[0] == "if":
            _, cond, then, other = u
            _units(then if _number(cond, scope) else other, scope, out, whole)
            continue
        x = _unit(u, scope, whole)
        if x is None:
            continue
        if whole:
            out += [[*x[:3], 1] for _ in range(int(x[3]))]
        elif out and out[-1][:3] == x[:3]:
            out[-1][3] += x[3]
        else:
            out.append(x)


def expand(wiring: Sequence[Sequence[Any]], segments: Mapping[str, Sequence[list]], params: Sequence[int],
           rank: int, *, whole: bool = False) -> list[list]:
    """A step's units at ``rank``: its ``wiring``'s items, each its segment's units (``segments``, by name) under the item's
    args, its numbers the step's ``params``; adjacent equal units merged. ``whole``: a unit a call, no operand abbreviated,
    and a collective's part of each other rank q ``["peer", q, source]``, the source its own part is at q."""
    base = {f"p{i}": int(v) for i, v in enumerate(params)} | {"r": int(rank)}
    out: list[list] = []
    for name, args in wiring:
        _units(segments[name], base | {f"a{i}": int(_number(a, base)) for i, a in enumerate(args)}, out, whole)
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
