"""Measure ΣK and N on one evaluated Boolean trace using finite, fixed programs."""

import argparse
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from . import require


def number(n):
    """LocalComplexity.number, least significant bit first after subtracting one."""
    require(n >= 0, "negative position or length")
    if not n:
        return "0"
    q, bit = divmod(n - 1, 2)
    return "1" + str(bit) + number(q)


def evaluate(bits, gates):
    """Wire 0 is false, 1 true. Each gate appends its result in execution order."""
    require(set(bits) <= {"0", "1"}, "expected a bitstring")
    wires = [0, 1, *map(int, bits)]
    for gate in gates:
        require(all(0 <= i < len(wires) for i in gate), "unavailable wire")
        match [wires[i] for i in gate]:
            case [a]:
                value = a
            case [a, b]:
                value = 1 - a * b
            case [test, yes, no]:
                value = yes if test else no
            case _:
                raise ValueError("expected copy, NAND or select")
        wires.append(value)
    return "".join(map(str, wires))


@dataclass(frozen=True)
class Leaf:
    """After branching on the prefix, read payload bits, compute gates and send spans.

    Each span gives its absolute start and the wire for each emitted bit. Every
    payload wire must occur in the output so matching determines the entire input.
    """

    reads: int
    spans: tuple[tuple[int, tuple[int, ...]], ...]
    gates: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        require(self.reads >= 0, "negative payload")
        end = -1
        used = set()
        for start, refs in self.spans:
            require(start > end and refs, "expected nonempty, sorted, maximal spans")
            end = start + len(refs)
            used.update(refs)
        require(used <= set(range(2 + self.reads + len(self.gates))), "unknown wire")
        require(set(range(2, 2 + self.reads)) <= used, "payload hidden from output")
        evaluate("0" * self.reads, self.gates)

    def match(self, trace, prefix):
        # Invert only the direct copies. Check the entire output, including
        # repeated wires, constants and any recomputation, on the inferred input.
        values = {}
        mask = 0
        for start, refs in self.spans:
            if start + len(refs) > len(trace):
                return None
            for i, wire in enumerate(refs, start):
                values[wire] = trace[i]
            mask |= ((1 << len(refs)) - 1) << start
        payload = "".join(values[i + 2] for i in range(self.reads))
        wires = evaluate(payload, self.gates)
        if any(
            wires[w] != trace[i]
            for start, refs in self.spans
            for i, w in enumerate(refs, start)
        ):
            return None
        sends = sum(
            len(number(start) + number(len(refs))) + len(refs)
            for start, refs in self.spans
        )
        return Block(mask, prefix + payload, len(prefix) + len(self.gates) + sends)


@dataclass(frozen=True)
class Block:
    mask: int
    x: str
    work: int


def blocks(program, trace):
    """One candidate per matching leaf. Unused selector paths halt without output."""
    require(set(trace) <= {"0", "1"}, "expected a bitstring")
    codes = sorted(program)
    for i, prefix in enumerate(codes):
        require(set(prefix) <= {"0", "1"}, "expected a binary selector")
        if i:
            require(
                not prefix.startswith(codes[i - 1]), "selectors must be prefix-free"
            )
        block = program[prefix].match(trace, prefix)
        if block and block.mask:
            yield block


def optimum(length, candidates, c, k=None):
    """A minimum-cost cover. With k supplied, minimize count under that cap."""
    require(c >= 0 and (k is None or k >= 0), "negative budget")
    eligible = [b for b in candidates if b.work <= c and (k is None or len(b.x) <= k)]

    @cache
    def solve(rest):
        if not rest:
            return 0, ()
        # Every cover must hit the first uncovered bit. Already covered
        # positions may recur. Each selected input pays its full length.
        best = None
        for block in eligible:
            if block.mask & (rest & -rest):
                tail = solve(rest & ~block.mask)
                if tail is not None:
                    cost = tail[0] + (len(block.x) if k is None else 1)
                    if best is None or cost < best[0]:
                        best = cost, (block,) + tail[1]
        return best

    return solve((1 << length) - 1)


def majority(groups):
    """Fit one binary prediction per group. Third label chooses OR versus AND."""
    gates, predictions = [], []
    for i in range(groups):
        a = 2 + 3 * i
        first = 2 + 3 * groups + len(gates)
        gates.extend(((a, a + 1, 0), (a, 1, a + 1), (a + 2, first + 1, first)))
        predictions.append(first + 2)
    return tuple(gates), tuple(predictions)


def learn(labels):
    """The learner sends its predictions, adding one copy per output."""
    require(
        labels and len(labels) % 3 == 0 and set(labels) <= {"0", "1"},
        "provide one or more triples of binary labels",
    )
    gates, predictions = majority(len(labels) // 3)
    trace = evaluate(labels, gates + tuple((i,) for i in predictions))
    errors = sum(trace[predictions[i // 3]] != y for i, y in enumerate(labels))
    return trace, dict(errors_before=labels.count("1"), errors_after=errors)


def programs(length):
    """Freeze F at a public length. Each code selects a whole or bisected interval."""
    mid = (length + 1) // 2
    spans = {"0": (0, length), "10": (0, mid), "11": (mid, length - mid)}
    literal = {
        p: Leaf(size, ((start, tuple(range(2, size + 2))),))
        for p, (start, size) in spans.items()
        if size
    }
    yield "literal", literal
    # A leading bit buys a choice between literal and constant runs.
    yield (
        "repeat",
        {
            **{"0" + p: leaf for p, leaf in literal.items()},
            **{
                "1" + p: Leaf(1, ((start, (2,) * size),))
                for p, (start, size) in spans.items()
                if size
            },
        },
    )
    groups, extra = divmod(length - 2, 7)
    if groups > 0 and not extra:
        gates, predictions = majority(groups)
        # The emitted trace includes the learner's output copies. F may
        # reuse a prediction wire to emit both copies of its value.
        refs = (*range(2 + 6 * groups), *predictions)
        yield "replay", {**literal, "0": Leaf(3 * groups, ((0, refs),), gates)}


def measure(trace, name, program, budgets, caps):
    """Sweep c and k for one F. Keep private payloads out of the metrics."""
    candidates = list(blocks(program, trace))
    caps = tuple(caps)
    for c in budgets:
        total = optimum(len(trace), candidates, c)
        for k in caps:
            count = optimum(len(trace), candidates, c, k)
            yield dict(
                program=name,
                trace_bits=len(trace),
                c=c,
                k=k,
                total_bits=total[0] if total else None,
                blocks=count[0] if count else None,
            )


def main(argv):
    parser = argparse.ArgumentParser(
        prog="verity calibrate learning local", description=__doc__
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--labels", default="101", help="binary label triples for the tiny learner"
    )
    source.add_argument(
        "--trace", type=Path, help="file containing one gate trace as 0/1 text"
    )
    parser.add_argument("--length", type=int, help="public gate count for --trace")
    parser.add_argument(
        "--program", nargs="+", help="fixed F names (literal, repeat or replay)"
    )
    parser.add_argument(
        "--c", type=int, nargs="+", default=[16, 18, 21], help="gate budgets per block"
    )
    parser.add_argument(
        "--k", type=int, nargs="+", default=[7], help="input bit caps for N only"
    )
    args = parser.parse_args(argv)
    if min(args.c + args.k) < 0:
        parser.error("budgets must be nonnegative")
    task = {}
    if args.trace is None:
        if args.length is not None:
            parser.error("--length is only for --trace")
        choices = dict(programs(2 + 7 * (len(args.labels) // 3)))
        try:
            trace, task = learn(args.labels)
        except ValueError as error:
            parser.error(str(error))
    else:
        if args.length is None or args.length < 0:
            parser.error(
                "provide a nonnegative --length fixed before reading the trace"
            )
        choices = dict(programs(args.length))
        trace = args.trace.read_text().strip()
        if len(trace) != args.length or set(trace) - {"0", "1"}:
            parser.error("expected a single 0/1 trace of the declared length")
    if args.program and set(args.program) - choices.keys():
        parser.error("available programs for this length: " + ", ".join(choices))
    selected = args.program or [
        name for name in choices if name != "repeat" or args.trace
    ]
    for name in selected:
        for row in measure(trace, name, choices[name], args.c, args.k):
            print(json.dumps(task | row))
