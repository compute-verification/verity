"""Small programs on bits whose products are known by hand, and the same measurement done the slow way: gate by gate.

`dot` is the counted call: lane k computes from a[k] and b[k], two bits each, seven gates of its own (eight in lane 0), beside a
constant and one gate that reads two lanes, and folds the lanes into a running pair. `coordinate` is one output of a linear map.
"""
import re

from verity_program import frontend
from verity_program.frontend import array, concat, fill, named, record, scan, scan_with
from verity_program.gates import and_, bits, not_, one, xor, zero
from verity_program.products import Products

LANE = array(2)
#: two lanes: a running pair, then two activations and two weights of two bits
PRODUCTS = Products(op="dot", x=(2, 2, 2), w=(6, 2, 2), within=r"lin\w*", entries="coordinate|lin_scan")


@named("dot")
def dot(state, a, b):
    ones, out = one(), []
    for k in range(2):
        q = xor(and_(a[k][0], b[k][0]), and_(a[k][1], b[k][1]))
        r = and_(not_(a[k][0]), not_(b[k][1]))
        s = xor(q, ones)
        out.append((not_(s) if k == 0 else s, r))
    x, y = state
    for s, r in out:
        x, y = xor(x, s), and_(y, r)
    return x, xor(y, and_(a[0][0], a[1][0]))


def zeros(n):
    return fill(array(n), zero())


@named("coordinate")
def coordinate(x, w):
    z = zero()
    state = z, z
    for i in range(0, len(x), 2):
        state = dot(state, x[i:i + 2], w[i:i + 2])
    return not_(state[0]), xor(*state)


@named("lin")
def lin(x, rows):
    """One output for each row of weights."""
    return scan_with(lambda x, s, w: (s, coordinate(x, w)), x, (), rows)[1]


@named("lin_tokens")
def lin_tokens(xs, w):
    """One output for each row of activations."""
    return scan_with(lambda w, s, x: (s, coordinate(x, w)), w, (), xs)[1]


@named("lin_scan")
def lin_scan(xs, w):
    z = zero()

    def step(w, state, x):
        state = dot(state, x, w)
        return state, xor(*state)
    return scan_with(step, w, (z, z), xs)


@record
class Inputs:
    x: object
    xs: object
    turns: object
    w1: object
    w2: object
    w3: object
    w4: object
    w5: object


SHAPES = Inputs(*(array(*s) for s in ((4, LANE), (2, array(4, LANE)), (3, array(2, LANE)), (4, array(4, LANE)),
                                      (3, array(4, LANE)), (4, LANE), (2, LANE), (2, array(4, LANE)))))


def net(i):
    h = lin(i.x, i.w1)
    pairs = frontend.Array(4, LANE, frontend.pack(h))
    g = lin(pairs, i.w2)
    t = lin_tokens(i.xs, i.w3)
    turns = lin_scan(i.turns, i.w4)
    z = zero()
    outside = dot((z, z), i.x[0:2], pairs[0:2])  # in no linear map, so it is not counted
    padded = lin(concat(i.x[0:2], fill(array(2, LANE), z)), i.w5)
    return h, g, t, turns, outside, padded


#: lin 4 x 4, 3 x 4, tokens 2 x 4, the loop 3 x 2, the padded one 2 x 4. x[0] and x[1] feed 4 outputs and the padded 2 (a constant is not counted). The loop's first output sums 2 products.
NET = dict(products=50, s_x=7, s_x_max=8, a_out=6, a_in=2)


def program(f=net, *shapes):
    family = bits()
    return family, frontend.build(family, f, *(shapes or (SHAPES,)))


class Expanded:
    """Every gate of a program, what it reads, and every call. A wire is a gate's number, or -1 - i for input i."""

    def __init__(self, family, defs):
        self.defs, self.names = defs, [tag.split("{")[0] for tag in family.tags]
        self.reads, self.calls = [], []

    def width(self, i):
        if i[0] == "axis":
            return i[1]
        a, b = self.width(i[1]), self.width(i[2])
        return a * b if i[0] == "prod" else a + b

    def run(self, d, args, inside=()):
        while self.defs[d][0] == "let":
            _, body, wires, d = self.defs[d]
            args = args + self.run(body, self.pick(args, wires), inside)
        form, *f = self.defs[d]
        if form == "prim":
            self.reads.append(tuple(args))
            return [len(self.reads) - 1]
        if form == "ret":
            return self.pick(args, f[2])
        if form == "scan":
            end = f[1]
            while self.defs[end][0] != "ret":
                end = self.defs[end][3 if self.defs[end][0] == "let" else 2]
            kept, made = self.width(self.defs[end][2][1]), []
            state, items = args[:kept], args[kept:]
            each = len(items) // f[0]
            for i in range(f[0]):
                out = self.run(f[1], state + items[i * each:(i + 1) * each], inside)
                state, made = out[:kept], made + out[kept:]
            return state + made
        name, first = self.names[f[0]], len(self.reads)
        out = self.run(f[1], args, (*inside, name))
        self.calls.append((name, inside, f[1], args, out, range(first, len(self.reads))))
        return out

    @staticmethod
    def pick(wires, runs):
        return [wires[first + r * outer + j * step] for first, n, step, k, outer in ((*r, 1, 0)[:5] for r in runs)
                for r in range(k) for j in range(n)]


def gate_by_gate(family, defs, inputs, products):
    """The measured quantities by their definitions, from every gate."""
    whole = Expanded(family, defs)
    whole.run(len(defs) - 1, [-1 - i for i in range(inputs)])
    lanes, feeds, known = [], {}, {}
    for name, inside, d, args, _, gates in whole.calls:
        if not re.fullmatch(products.op, name) or not any(re.fullmatch(products.within, n) for n in inside):
            continue
        if d not in known:
            alone = Expanded(family, defs)  # its own inputs, so one wire given to two lanes is still two inputs
            alone.run(d, [-1 - i for i in range(len(args))])
            needs, known[d] = [], []
            for reads in alone.reads:
                needs.append(set().union(*(needs[r] if r >= 0 else {r} for r in reads)))
            for k in range(products.x[1]):
                mine = [{-1 - i for i in range(first + k * bits, first + (k + 1) * bits)}
                        for first, _, bits in (products.x, products.w)]
                known[d].append((mine[0], [g for g, need in enumerate(needs) if need and need <= mine[0] | mine[1]]))
        for x, own in known[d]:
            lanes.append([gates.start + g for g in own])
            for wire in {args[-1 - i] for i in x}:
                if wire < 0 or whole.reads[wire]:
                    feeds[wire] = feeds.get(wire, 0) + 1
    fed = []
    for name, _, _, _, out, gates in whole.calls:
        if re.fullmatch(products.entries, name):
            for wire in out:
                seen, todo = set(), [wire]
                while todo:
                    g = todo.pop()
                    if g in gates and g not in seen:
                        seen.add(g)
                        todo += whole.reads[g]
                fed.append(sum(not seen.isdisjoint(own) for own in lanes))
    sizes = [len(own) for own in lanes]
    half = len(whole.reads) // 2
    return dict(gates=len(whole.reads), products=len(lanes), s_x=min(sizes), s_x_max=max(sizes), a_out=max(feeds.values()),
                a_in=min(n for n in fed if n)), sum(own[0] < half <= own[-1] for own in lanes)
