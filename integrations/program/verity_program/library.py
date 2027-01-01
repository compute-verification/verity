"""Turn the shared circuits, as `library/circuits` defines them, into programs on bits.

A definition there is a list of calls, batches and scans over views of earlier results. So is a body here, and each step
becomes one step. A batch and a scan become loops. A word becomes its bits, lowest first. A word operation becomes a call of
its circuit in the library. An AND, XOR, NOT or constant is a gate of Core's, and taking a bit of a word is wiring. Every other
definition keeps its name, as a call.
"""
from verity.circuits import refs as R
from verity.circuits.boolean import gate_kind, is_constant_bit
from verity.circuits.defs import CompositeDefinition, PrimitiveDefinition, bind
from verity.circuits.population import BIT_OF_ID, WORD_OF_ID
from verity.circuits.program import boolean_body
from verity.circuits.types import Array as ArrayT
from verity.circuits.types import Value

from . import frontend
from .frontend import Array, Wire, array, cut, here, join, merge, scan_with, total
from .gates import and_, bits, not_, one, tree, xor, zero
from .views import beside, copy, whole, wires


def width(t):
    """How many bits a type has."""
    if isinstance(t, Value):
        return t.w
    if isinstance(t, ArrayT):
        return t.n * width(t.elem)
    return sum(map(width, parts(t)))


def parts(t):
    return [f[1] if isinstance(f, tuple) else f for f in t.fields]


def spread(t, leaf, count, at=0):
    """The bits of consecutive words, as (first bit, words, bits a word) pieces."""
    if w := t.homogeneous_width():
        yield at + leaf * w, count, w
    else:
        items = ((i, t.elem) for i in range(leaf // t.elem.leaves, t.n)) if isinstance(t, ArrayT) else enumerate(parts(t))
        if isinstance(t, ArrayT):
            i = leaf // t.elem.leaves
            at, leaf = at + i * width(t.elem), leaf - i * t.elem.leaves
        for _, u in items:
            if not count:
                return
            n = min(count, u.leaves - leaf)
            if n > 0:
                yield from spread(u, leaf, n, at)
                count, leaf = count - n, 0
            else:
                leaf -= u.leaves
            at += width(u)


class Library:
    """Definitions translated so far. All go into one module, so a shared one is stored once."""
    def __init__(self):
        self.family = bits()
        self.module, self.made = frontend.Module(self.family), {}

    def define(self, fn):
        """The number of a definition, and its bits out."""
        if fn.id not in self.made:
            out = width(fn.signature()[1])
            if isinstance(fn, PrimitiveDefinition):
                kind = gate_kind(fn)
                if kind:
                    d = self.gate({"not": not_, "and": and_, "xor": xor}[kind[0]], kind[1])
                elif is_constant_bit(fn):
                    d = self.gate(one if fn.evaluate() else zero, 0)
                elif bit := BIT_OF_ID.fullmatch(fn.id):
                    d = self.module.define(lambda x: x[int(bit[2])], array(int(bit[1])))[0]
                elif WORD_OF_ID.fullmatch(fn.id):
                    d = self.module.define(lambda x: x, array(out))[0]
                else:
                    d = self.module.intern("annotate", self.family.tag(fn.id), self.define(boolean_body(fn))[0])
            else:
                d = self.module.intern("annotate", self.family.tag(fn.id), self.body(fn))
            self.made[fn.id] = d, out
        return self.made[fn.id]

    def gate(self, f, n):
        """One gate, or a tree of them for more than two inputs."""
        if n > 2:
            return self.module.define(lambda x: tree(f, *x), array(n))[0]
        d = self.module.define(lambda x: f(*x), array(n))[0]
        return self.module.defs_list()[d][1]  # the gate itself, not a body that calls it

    def body(self, fn):
        body, given = fn.body, [t for _, t in fn.body.params]
        steps = [(n, *self.define(n.fn)) for n in body.nodes]

        def main(x):
            at, start = {}, 0
            for i, t in enumerate(given):
                at["p", i] = start, t
                start += width(t)
            for i, (n, d, out) in enumerate(steps):
                made = step(n, d, out, [Wire(here(), view(a.refs, at)) for a in n.args])
                at["n", i] = made.runs[0][0] if made.runs else 0, n.type if hasattr(n, "type") else result(n)
            out = view(body.ret, at)
            return Array(total(out), 1, Wire(here(), out))
        return self.module.define(main, array(sum(map(width, given))))[0]


def result(n):
    """The type a step makes."""
    t = n.fn.signature()[1]
    if n.form == "batch":
        return ArrayT(n.n, t)
    return type(t)((t.fields[0], ArrayT(n.n, t.fields[1]))) if n.form == "scan" else t


def view(refs, at):
    """A library reference as runs of wires."""
    def of(space, i, leaf, count, stride=1):
        start, t = at[space, i]
        if stride == 1 or count == 1:
            for first, n, w in spread(t, leaf, count):
                yield start + first, n * w, 1
            return
        if stride == 0:
            (first, _, w), = spread(t, leaf, 1)
            yield (start + first, count, 0) if w == 1 else (start + first, w, 1, count, 0)
            return
        w = t.homogeneous_width()
        if w is None:
            for j in range(count):
                yield from of(space, i, leaf + j * stride, 1)
        else:
            yield (start + leaf * w, count, stride) if w == 1 else (start + leaf * w, w, 1, count, stride * w)

    def runs(r):
        if isinstance(r, R.Affine):
            yield from of(r.space, r.idx, r.base, r.count) if r.count else ()
        elif isinstance(r, R.Strided):
            for q in range(-(-r.count // r.inner)) if r.inner > 1 else ():
                yield from of(r.space, r.idx, r.base + q * r.outer_stride, min(r.inner, r.count - q * r.inner), r.inner_stride)
            if r.inner == 1:
                yield from of(r.space, r.idx, r.base, r.count, r.outer_stride)
        elif isinstance(r, R.Concat):
            for p in r.parts:
                yield from runs(p)
        elif isinstance(r, R.Grid):
            for p in r.pieces():
                yield from runs(p)
        else:
            for space, i, leaf in r:
                yield from of(space, i, leaf, 1)
    return merge(runs(refs))


def step(n, d, out, args):
    call = lambda *a: here().bind(d, a, array(out))
    if n.form in ("primitive", "call"):
        return call(*args).wires
    if n.form == "batch":
        shared = [ax is None for ax in n.axes]
        items = [mapped(w, a.type, ax, n.n) for w, a, ax in zip(args, n.args, n.axes) if ax is not None]
        sizes = [total(w.runs) // (1 if one else n.n) for w, one in zip(args, shared)]
        once = join([w for w, one in zip(args, shared) if one])

        def member(once, _, item):
            return (), call(*deal(shared, sizes, once.wires, item.wires))
        return scan_with(member, Array(total(once.runs), 1, once), (), paired(items, n.n))[1].wires
    carry, xs, once = args[0], args[1:1 + n.n_xs], join(args[1 + n.n_xs:])
    kept = total(carry.runs)

    def turn(once, state, item):
        both = call(state, item, once)
        return both[:kept], both[kept:]
    last, made = scan_with(turn, Array(total(once.runs), 1, once), Array(kept, 1, carry), paired(xs, n.n))
    return Wire(here(), merge([*last.wires.runs, *made.wires.runs]))


def paired(parts, n):
    parts = [w for w in parts if w.runs]
    return beside(parts, n) if parts else Array(n, array(0), Wire(here(), ()))


def mapped(w, t, axis, n):
    """An argument with its mapped axis first."""
    before = 1
    for _ in range(axis):
        before, t = before * t.n, t.elem
    if before == 1:
        return w
    return wires(whole(copy(w), (before, n, -1)).transpose((1, 0, 2)))


def deal(shared, sizes, once, item):
    """The arguments of one member, in the order it takes them."""
    at = {True: 0, False: 0}
    for one, size in zip(shared, sizes):
        w = once if one else item
        yield Wire(w.scope, cut(w.runs, at[one], at[one] + size))
        at[one] += size


def translate(fn, library=None):
    """The family and definitions of one library circuit. Given a library, what it translated before is reused."""
    fn = bind(fn) if isinstance(fn, CompositeDefinition) else fn
    with frontend.BUILDING:
        library, outer = library or Library(), frontend.MODULE
        frontend.MODULE = library.module
        try:
            d, _ = library.define(fn)
            defs = frontend.reachable(library.module.defs_list(), d)
        finally:
            frontend.MODULE = outer
    return library.family, defs
