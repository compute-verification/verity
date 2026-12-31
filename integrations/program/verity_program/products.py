"""How the counted products sit in a program on bits: how many there are, how many gates the smallest takes, how many of them one
wire feeds, and how few feed one output.

A counted product is one lane of a named call, such as a tensor core's dot step. Nothing is expanded except one such call. How many
products a wire feeds is worked out backwards: from how often the outputs of a definition are used, to how often its inputs are.
Each definition is asked once for each pattern of uses, and wires are kept as positions, so billions of unused ones cost nothing.
"""
import re
from dataclasses import dataclass

import numpy as np

from .frontend import wires_of

NONE = np.empty(0, np.int64)


@dataclass(frozen=True)
class Products:
    """The products of the calls whose name matches `op`, inside a call that matches `within`. `x` and `w` say which of the call's
    inputs are the activations and the weights: the first wire, how many lanes, and bits a lane. `entries` are the calls whose
    outputs fan-in is measured at."""
    op: str
    x: tuple
    w: tuple
    within: str
    entries: str


def merged(pairs):
    """Uses added up by wire."""
    pairs = [p for p in pairs if len(p[0])]
    if not pairs:
        return NONE, NONE
    at, back = np.unique(np.concatenate([p for p, _ in pairs]), return_inverse=True)
    return at, np.bincount(back, np.concatenate([v for _, v in pairs])).astype(np.int64)


class Uses:
    """The uses of a body's wires, kept by the step that makes each wire. The body's own inputs count as a step."""
    def __init__(self, steps):
        self.starts = np.array([0] + [start for _, _, start in steps], np.int64)
        self.held = [[] for _ in self.starts]

    def add(self, wires, times):
        if not len(wires):
            return
        k = np.searchsorted(self.starts, wires, "right") - 1  # of steps that start at one place, the last, which makes the wire
        order = np.argsort(k, kind="stable")
        k, wires, times = k[order], wires[order], times[order]
        cuts = np.flatnonzero(np.diff(k, prepend=-1))
        for lo, hi in zip(cuts, [*cuts[1:], len(k)]):
            self.held[k[lo]].append((wires[lo:hi] - self.starts[k[lo]], times[lo:hi]))

    def of(self, i):
        return merged(self.held[i])


class Measure:
    def __init__(self, family, defs, products):
        self.family, self.defs, self.p = family, defs, products
        self.wiring, self.used, self.needed, self.shape = {}, {}, {}, {}
        self.gates, self.lanes, self.ins, self.outs, self.chains = [], [], [], [], {}
        named = [n.split("{")[0] for n in family.tags]
        self.is_op, self.inside, self.entry = ([bool(re.fullmatch(p, n)) for n in named]
                                               for p in (products.op, products.within, products.entries))
        for d, (form, *f) in enumerate(defs):
            if form == "prim":
                gates, ins, outs = 1, f[0], 1
            elif form == "ret":
                gates, ins, outs = 0, wires_of(f[0]), wires_of(f[1])
            elif form == "let":
                gates = self.gates[f[0]] + self.gates[f[2]]
                ins, outs = self.ins[f[2]] - self.outs[f[0]], self.outs[f[2]]
            elif form == "annotate":
                gates, ins, outs = self.gates[f[1]], self.ins[f[1]], self.outs[f[1]]
            elif form == "scan":
                n, step = f
                kept = self.kept(step)
                gates = n * self.gates[step]
                ins, outs = (kept + n * (x - kept) for x in (self.ins[step], self.outs[step]))
            else:
                raise NotImplementedError(form)
            self.gates.append(gates), self.ins.append(ins), self.outs.append(outs)

    # Reading a definition

    def chain(self, d):
        """The steps of a body, as (definition, field that wires it, first wire it makes), and the `ret` it ends in."""
        if d not in self.chains:
            steps, start, at = [], self.ins[d], d
            while self.defs[at][0] == "let":
                body = self.defs[at][1]
                steps.append((body, at, start))
                start, at = start + self.outs[body], self.defs[at][3]
            self.chains[d] = steps, at
        return self.chains[d]

    def kept(self, step):
        """How many wires of state a loop's step returns."""
        while self.defs[step][0] in ("let", "annotate"):
            step = self.defs[step][3 if self.defs[step][0] == "let" else 2]
        return wires_of(self.defs[step][2][1])

    def source(self, d, at):
        """The wires that these ports of definition d's wiring read."""
        if d not in self.wiring:
            runs = self.defs[d][2 if self.defs[d][0] == "let" else 3]
            table = np.array([(*r, 1, 0) if len(r) == 3 else r for r in runs], np.int64).reshape(-1, 5)
            self.wiring[d] = table, np.concatenate([[0], np.cumsum(table[:, 1] * table[:, 3])])
        table, start = self.wiring[d]
        i = np.searchsorted(start, at, "right") - 1
        first, n, step, _, outer = table[i].T
        j = at - start[i]
        return first + j // n * outer + j % n * step

    def through(self, step):
        """The state wires that a step hands on untouched."""
        end = step
        while self.defs[end][0] == "annotate":
            end = self.defs[end][2]
        end, at = self.chain(end)[1], np.arange(self.kept(step))
        return self.source(end, at) == at

    # How many products each wire feeds

    def uses(self, d, at, times, within=False):
        """From how many products use each output of d (`times`, at ports `at`) to how many use each input, with the most that use
        one gate inside."""
        key = d, within, at.tobytes(), times.tobytes()
        if key not in self.used:
            self.used[key] = self.uses_of(d, at, times, within)
        return self.used[key]

    def uses_of(self, d, at, times, within):
        form, *f = self.defs[d]
        if not len(at) and not self.count(d, within):
            return NONE, NONE, 0
        if form == "prim":
            return NONE, NONE, int(times.max(initial=0)) if self.defs[d][1] else 0
        if form == "annotate":
            in_, made, most = self.uses(f[1], at, times, within or self.inside[f[0]])
            if within and self.is_op[f[0]]:
                first, lanes, bits = self.p.x
                x = np.arange(first, first + lanes * bits)
                in_, made = merged([(in_, made), (x, np.ones_like(x))])
            return in_, made, most
        if form == "scan":
            return self.uses_of_loop(*f, at, times, within)
        steps, end = self.chain(d)
        most, found = 0, Uses(steps)
        found.add(self.source(end, at) if len(at) else NONE, times)
        for i in range(len(steps), 0, -1):
            body, let, _ = steps[i - 1]
            ports, n = found.of(i)
            if len(ports) or self.count(body, within):
                p, n, inner = self.uses(body, ports, n, within)
                most = max(most, inner)
                found.add(self.source(let, p) if len(p) else NONE, n)
        return *found.of(0), most

    def uses_of_loop(self, n, step, at, times, within):
        """The last turn first. State that every turn hands on untouched is added up at the end."""
        kept, most, given = self.kept(step), 0, []
        each, made = self.ins[step] - kept, self.outs[step] - kept
        state = at < kept
        same = self.through(step)
        now, later = (at[state], times[state]), (at[~state] - kept, times[~state])
        given.append((now[0][same[now[0]]], now[1][same[now[0]]]))
        now = now[0][~same[now[0]]], now[1][~same[now[0]]]
        cut = np.searchsorted(later[0], np.arange(n + 1) * made)
        turns = np.flatnonzero(np.diff(cut))
        i, waiting = n - 1, len(turns) - 1
        while i >= 0:
            mine = slice(cut[i], cut[i + 1])
            p = np.concatenate([now[0], later[0][mine] - i * made + kept])
            p, t, inner = self.uses(step, p, np.concatenate([now[1], later[1][mine]]), within)
            most = max(most, inner)
            old = p < kept
            shared = old.copy()
            shared[old] = same[p[old]]
            after = p[old & ~shared], t[old & ~shared]
            while waiting >= 0 and turns[waiting] >= i:
                waiting -= 1
            # Until the next turn whose own outputs are used, every turn is like this one, if this one was like that too.
            until = turns[waiting] if waiting >= 0 else -1
            alike = cut[i] == cut[i + 1] and all(map(np.array_equal, after, now))
            many = i - until if alike else 1
            given.append((p[shared], t[shared] * many))
            if each:
                ports = p[~old] - kept
                turn = np.arange(i - many + 1, i + 1)[:, None]
                given.append(((kept + turn * each + ports[None]).reshape(-1), np.tile(t[~old], many)))
            now, i = after, i - many
        return *merged([*given, now]), most

    def count(self, d, within=False):
        """How many products are in a definition."""
        if not self.lanes:
            for form, *f in self.defs:
                if form == "annotate":
                    out, in_ = self.lanes[f[1]]
                    in_ += self.p.x[1] if self.is_op[f[0]] else 0
                    self.lanes.append((in_ if self.inside[f[0]] else out, in_))
                elif form == "let":
                    self.lanes.append(tuple(a + b for a, b in zip(self.lanes[f[0]], self.lanes[f[2]])))
                else:
                    self.lanes.append(tuple(f[0] * a for a in self.lanes[f[1]]) if form == "scan" else (0, 0))
        return self.lanes[d][within]

    # One counted call

    def flat(self, d):
        """A definition gate by gate: each gate's operands, and the outputs. An input wire i is -1 - i."""
        gates = []

        def run(d, args):
            form, *f = self.defs[d]
            if form == "prim":
                gates.append(args)
                return [len(gates) - 1]
            if form == "annotate":
                return run(f[1], args)
            if form == "scan":
                n, step = f
                kept = self.kept(step)
                state, items, out = args[:kept], args[kept:], []
                each = self.ins[step] - kept
                for i in range(n):
                    got = run(step, state + items[i * each:(i + 1) * each])
                    state, out = got[:kept], out + got[kept:]
                return state + out
            steps, end = self.chain(d)
            env = list(args)
            for body, let, _ in steps:
                env += run(body, [env[i] for i in self.source(let, np.arange(self.ins[body]))])
            return [env[i] for i in self.source(end, np.arange(self.outs[end]))]
        return gates, run(d, [-1 - i for i in range(self.ins[d])])

    def lane_shape(self, d):
        """For each lane of a counted call: its gates, which read nothing but that lane, and the outputs they reach. Also the
        inputs that each output reads."""
        if d in self.shape:
            return self.shape[d]
        gates, out = self.flat(d)
        lanes = self.p.x[1]

        def slot(wire):
            for side, (first, n, bits) in enumerate((self.p.x, self.p.w)):
                if first <= wire < first + n * bits:
                    return 1 << (side * lanes + (wire - first) // bits)
            return 1 << 2 * lanes
        reads, needs, members, both = [], [], [[] for _ in range(lanes)], [False] * lanes
        for g, args in enumerate(gates):
            r = n = 0
            for a in args:
                r |= reads[a] if a >= 0 else slot(-1 - a)
                n |= needs[a] if a >= 0 else 1 << (-1 - a)
            reads.append(r), needs.append(n)
            lane = (r | r >> lanes) & (1 << lanes) - 1
            if r and not r >> 2 * lanes and not lane & lane - 1:
                k = lane.bit_length() - 1
                members[k].append(g)
                both[k] |= r == (1 << k | 1 << lanes + k)
        if not all(both):
            raise ValueError("a lane has no gate of its own that reads both its numbers")
        reached = [0] * len(gates)
        for port, w in enumerate(out):
            if w >= 0:
                reached[w] |= 1 << port
        for g in range(len(gates) - 1, -1, -1):
            for a in gates[g]:
                if a >= 0:
                    reached[a] |= reached[g]
        reach = []
        for m in members:
            r = 0
            for g in m:
                r |= reached[g]
            reach.append(r)
        self.shape[d] = members, reach, [needs[w] if w >= 0 else 1 << (-1 - w) for w in out]
        return self.shape[d]

    # How many products reach an output

    def reaching(self, d, at, within=False):
        """How many products in d reach these outputs of it, and the inputs that the outputs read."""
        key = d, within, at.tobytes()
        if key not in self.needed:
            self.needed[key] = self.reaching_of(d, at, within)
        return self.needed[key]

    def reaching_of(self, d, at, within):
        form, *f = self.defs[d]
        if not len(at):
            return 0, NONE
        if form == "prim":
            return 0, np.arange(f[0])
        if form == "annotate":
            within = within or self.inside[f[0]]
            if not (within and self.is_op[f[0]]):
                return self.reaching(f[1], at, within)
            _, reach, needs = self.lane_shape(d)
            mask, need = sum(1 << int(p) for p in at), 0
            for p in at:
                need |= needs[p]
            return sum(bool(r & mask) for r in reach), np.array([i for i in range(self.ins[d]) if need >> i & 1], np.int64)
        if form == "scan":
            n, step = f
            kept = self.kept(step)
            each, made = self.ins[step] - kept, self.outs[step] - kept
            state, later, given, total = at[at < kept], at[at >= kept] - kept, [], 0
            cut = np.searchsorted(later, np.arange(n + 1) * made)
            for i in range(n - 1, -1, -1):
                k, p = self.reaching(step, np.concatenate([state, later[cut[i]:cut[i + 1]] - i * made + kept]), within)
                total += k
                state = p[p < kept]
                given.append(p[p >= kept] + i * each)
            return total, np.unique(np.concatenate([state, *given]))
        steps, end = self.chain(d)
        total, found = 0, Uses(steps)
        found.add(self.source(end, at), np.ones_like(at))
        for i in range(len(steps), 0, -1):
            body, let, _ = steps[i - 1]
            k, p = self.reaching(body, found.of(i)[0], within)
            total += k
            found.add(self.source(let, p) if len(p) else NONE, np.ones_like(p))
        return total, found.of(0)[0]

    # Cutting the gates into blocks

    def split(self, cuts):
        """How many products have gates on both sides of one of these cuts. A cut is a number of gates, in the order they run."""
        found = set()
        for cut in cuts:
            d, before, within = len(self.defs) - 1, 0, False
            while 0 < cut - before < self.gates[d]:
                form, *f = self.defs[d]
                if form == "annotate":
                    within = within or self.inside[f[0]]
                    if within and self.is_op[f[0]]:
                        found |= {(before, k) for k, m in enumerate(self.lane_shape(d)[0]) if m[0] < cut - before <= m[-1]}
                        break
                    d = f[1]
                elif form == "scan":
                    d = f[1]
                    before += (cut - before) // self.gates[d] * self.gates[d]
                elif form == "let":
                    here = self.gates[f[0]]
                    d, before = (f[0], before) if cut - before < here else (f[2], before + here)
                else:
                    break
        return len(found)

    def result(self):
        root = len(self.defs) - 1
        at, times, inner = self.uses(root, NONE, NONE)
        ops, entries = set(), {}
        for d, within in self.reached(root):
            form, *f = self.defs[d]
            if form == "annotate":
                within = within or self.inside[f[0]]
                if within and self.is_op[f[0]]:
                    ops.add(d)
                if self.entry[f[0]]:
                    entries[d, within] = [self.reaching(d, np.array([p]), within)[0] for p in range(self.outs[d])]
        sizes = [len(m) for d in ops for m in self.lane_shape(d)[0]]
        starts, total = [], 0
        body = root
        while self.defs[body][0] == "annotate":
            body = self.defs[body][2]
        for step, _, _ in self.chain(body)[0]:
            starts.append(total)
            total += self.gates[step]
        return dict(gates=self.gates[root], products=self.count(root), s_x=min(sizes), s_x_max=max(sizes),
                    a_out=max(inner, int(times.max(initial=0))), a_in=min(k for e in entries.values() for k in e if k),
                    split=dict(by_root_call=self.split(starts), halves=self.split([self.gates[root] // 2])))

    def reached(self, root):
        """Every definition that runs, with whether it runs inside a counted region."""
        seen, todo = set(), [(root, False)]
        while todo:
            d, within = todo.pop()
            if (d, within) in seen or not self.count(d, within):
                continue
            seen.add((d, within))
            form, *f = self.defs[d]
            if form == "annotate":
                todo.append((f[1], within or self.inside[f[0]]))
            elif form == "scan":
                todo.append((f[1], within))
            elif form == "let":
                todo += [(f[0], within), (f[2], within)]
        return seen


def measure(family, defs, products):
    return Measure(family, defs, products).result()
