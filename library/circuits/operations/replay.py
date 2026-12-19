"""Compiled and traced circuits replayed as gates on another circuit, and a traced circuit cut by the parameters it reads."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import accumulate

from verity.circuits import boolean as BL
from verity.circuits.boolean import trace as TR
from verity.circuits.boolean.forms import NOT, ONE, ZERO
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import bits as BS

__all__ = ["own_gates", "replay", "replay_traced", "replayed", "split", "sub"]


def replay(c: BS.Compiled, C, args: list) -> list:
    """The compiled body ``c``'s gates on ``C`` over the forms ``args`` (its parameter leaves), its calls inlined: its return's
    forms."""
    W = [ZERO, ONE, *args] + [None] * (c.size - 2 - len(args))
    for step in c.steps:
        if step[0] == "gates":
            for kind, out, a, b in step[1]:
                for o, x, y in zip(out.tolist(), a.tolist(), b.tolist()):
                    W[o] = C.AND(W[x], W[y]) if kind == 0 else W[x] ^ W[y] if kind == 1 else NOT(W[x])
        elif step[0] == "call":
            _, child, members, base, w = step
            for m, row in enumerate(members.tolist()):
                W[base + m * w:base + (m + 1) * w] = replay(child, C, [W[i] for i in row])
        else:
            raise TypeError(f"{c.target}: a scan is not inlined")
    return [W[i] for i in c.ret_idx.tolist()]


def replayed(inner: CompositeDefinition, statics: Sequence[str], signature: Callable) -> Callable:
    """The builder (`EW.specialized`'s) of ``inner``'s circuit at each binding: ``inner`` compiled and its gates replayed over the
    leaves of the elements it is given, in order, whatever ``signature`` groups them into."""
    def build(S):
        c = BS.compile(bind(inner, **{k: getattr(S, k) for k in statics}))
        widths = BL.elements(signature(S)[1])
        ends = [sum(widths[:i + 1]) for i in range(len(widths))]

        def run(C, *elements):
            out = replay(c, C, [f for e in elements for f in e])
            return [out[e - w:e] for w, e in zip(widths, ends)]
        return run
    return build


def own_gates(part: CompositeDefinition) -> Callable:
    """A builder for the traced ``part``, its own gates on a circuit: with one, Flock's flat lowering runs each activation of
    the part and keeps a word for what it returns, not for each of its gates. The circuit it lowers to is the same. A part
    with statics takes them first."""
    def gates(C, S, *elements):
        bound = bind(part, **{k: getattr(S, k) for k in part.statics})
        out = replay(BS.compile(bound), C, [f for e in elements for f in e])
        ends = list(accumulate(BL.elements(bound.signature()[1])))
        return [out[a:e] for a, e in zip([0, *ends], ends)]
    return gates if part.statics else lambda C, *elements: gates(C, None, *elements)


def replay_traced(T: TR.Traced, C, bits: list) -> list:
    """``T``'s outputs over the forms ``bits`` (its inputs, in order), its ANDs made by ``C`` (so CSE shares those ``C`` has)."""
    w = [ZERO, ONE] + list(bits)
    for kind, ops in T.gates:
        a = w[ops[0]]
        w.append(C.AND(a, w[ops[1]]) if kind == "and" else a ^ w[ops[1]] if kind == "xor" else NOT(a))
    return [w[o] for o in T.outputs]


def sub(T: TR.Traced, keep: list[int], inputs: list[int], outputs: list[int]) -> TR.Traced:
    """The gates ``keep`` of ``T`` (indices, ascending) as a circuit of their own: its inputs the wires ``inputs`` of ``T`` in order,
    its outputs the wires ``outputs``. Every operand of a kept gate is a constant, one of ``inputs`` or a kept gate."""
    new = {0: 0, 1: 1, **{w: 2 + k for k, w in enumerate(inputs)}}
    gates: list[tuple[str, tuple[int, ...]]] = []
    for i in keep:
        kind, ops = T.gates[i]
        gates.append((kind, tuple(new[o] for o in ops)))
        new[T.first_gate + i] = 2 + len(inputs) + len(gates) - 1
    counts = {k: sum(1 for g, _ in gates if g == k) for k in ("and", "xor", "not")}
    return TR.Traced(len(inputs), gates, [new[o] for o in outputs], counts)


def split(T: TR.Traced, widths: list[int], shared: int, own: int | None) -> tuple[TR.Traced, TR.Traced, TR.Traced]:
    """``T``'s gates by the parameters they read (``widths``: bits per parameter): those reading only parameter ``shared``, those
    reading only parameter ``own`` (none when ``own`` is None), the rest. Returns the first two as circuits from their
    parameter's bits to their frontier (their gates the rest read), and the rest as a circuit from the parameters, each of the
    two followed by its frontier, to ``T``'s outputs."""
    starts = [2 + sum(widths[:p]) for p in range(len(widths))]
    wires = [list(range(s, s + n)) for s, n in zip(starts, widths)]
    sup = [0, 0] + [1 << p for p, n in enumerate(widths) for _ in range(n)]
    for _, ops in T.gates:
        m = 0
        for o in ops:
            m |= sup[o]
        sup.append(m)
    first, n = T.first_gate, len(T.gates)

    def part(p: int) -> tuple[list[int], list[int]]:
        keep = [i for i in range(n) if sup[first + i] == 1 << p]
        mine = {first + i for i in keep}
        read = {o for i, (_, ops) in enumerate(T.gates) if sup[first + i] != 1 << p for o in ops if o in mine}
        return keep, sorted(read | (mine & set(T.outputs)))

    (ks, fs), (ko, fo) = part(shared), part(own) if own is not None else ([], [])
    inputs = [w for p in range(len(widths)) for w in wires[p] + (fs if p == shared else fo if p == own else [])]
    drop = set(ks) | set(ko)
    rest = sub(T, [i for i in range(n) if i not in drop], inputs, T.outputs)
    return sub(T, ks, wires[shared], fs), sub(T, ko, wires[own] if own is not None else [], fo), rest
