"""Turn a program on numbers into the same program on bits, of Core's Boolean gates.

A flag becomes one wire, and a number 32, lowest bit first. Each operation becomes a call of a function of that name, built from smaller
functions down to single gates: a float operation from the shared library's circuit for it, a whole-number one from an adder below.
Loops, branches, sharing and names stay as they are, so the file stays small.

A program does not say which of its wires are flags. The caller says it for the inputs, and the rest follows. Where a flag
and a number meet, as in a counter that starts at a flag's zero, the flag is widened.
"""
from . import frontend, gates, kernels, views
from .frontend import Array, Wire, array, here, join, named, pack, total
from .gates import CONTROL, FLOATS, PRICES, ROOM, and_, not_, one, tree, xor, zero

WORD = 32


# Types are runs of (how many wires, bits in each).
def kinds(runs):
    out = []
    for n, w in runs:
        if n and out and out[-1][1] == w:
            out[-1] = out[-1][0] + n, w
        elif n:
            out.append((n, w))
    return tuple(out)


def bits(kind):
    return sum(n * w for n, w in kind)


def count(kind):
    return sum(n for n, _ in kind)


def part(kind, start, stop):
    out = []
    for n, w in kind:
        a, b = max(start, 0), min(stop, n)
        if a < b:
            out.append((b - a, w))
        start, stop = start - n, stop - n
    return kinds(out)


def times(n, kind):
    return kinds([(n * kind[0][0], kind[0][1])] if len(kind) == 1 else kind * n)


def meet(a, b):
    """The type both can be widened to."""
    a, b, out = list(a), list(b), []
    assert count(a) == count(b), "different numbers of wires"
    while a:
        (n, v), (m, w) = a.pop(), b.pop()
        k = min(n, m)
        out.append((k, max(v, w)))
        a += [(n - k, v)] if n > k else []
        b += [(m - k, w)] if m > k else []
    return kinds(reversed(out))


# Whole numbers, lowest bit first. Each is a function of smaller ones.
@named("mux")
def mux(s, a, b):
    """a if s, or else b."""
    return xor(b, and_(s, xor(a, b)))


@named("full adder")
def full_adder(a, b, carry):
    half = xor(a, b)
    return xor(half, carry), xor(a, and_(half, xor(a, carry)))


def word(*xs):
    return Array(len(xs), 1, join(xs))


@named("adder")
def adder(a, b, carry):
    """The sum, and the carry out."""
    out = []
    for x, y in zip(a, b):
        s, carry = full_adder(x, y, carry)
        out.append(s)
    return word(*out), carry


@named("complement")
def complement(a):
    return word(*(not_(x) for x in a))


@named("choose")
def choose(s, a, b):
    """The word a if s, or else b."""
    return word(*(mux(s, x, y) for x, y in zip(a, b)))


def less(a, b):
    """a < b: adding a to the opposite of b does not carry out."""
    return not_(adder(a, complement(b), one())[1])


@named("equal")
def equal(a, b):
    return tree(and_, *(not_(xor(x, y)) for x, y in zip(a, b)))


def add(a, b):
    return adder(a, b, zero())[0]


def sub(a, b):
    """a - b, or zero when b is larger."""
    difference, enough = adder(a, complement(b), one())
    return word(*(and_(enough, x) for x in difference))


def constant(k, n=WORD):
    """At most two gates: a zero and a one that its bits share."""
    assert 0 <= k < 2 ** n, f"{k} does not fit in {n} bits"
    lo, hi = zero() if k != 2 ** n - 1 else None, one() if k else None
    return word(*(hi if k >> j & 1 else lo for j in range(n)))


@named("division step")
def division_step(rest, k, x):
    """Bring down one bit, and take k away if it fits."""
    rest = word(x, *rest[:-1])
    difference, fits = adder(rest, complement(k), one())
    return choose(fits, difference, rest), fits


def ceil_div(a, k):
    """a / k, rounded up."""
    lo, n = zero(), len(a)
    a = add(a, constant(k - 1))
    if k & (k - 1) == 0:
        j = k.bit_length() - 1
        return word(*a[j:], *[lo] * j)

    def step(s, x):
        rest, k = s
        rest, fits = division_step(rest, k, x)
        return (rest, k), fits
    from .frontend import scan
    fits = scan(step, (word(*[lo] * n), constant(k)), word(*(a[i] for i in reversed(range(n)))))[1]
    return word(*(fits[i] for i in reversed(range(n))))


#: Each operation on whole numbers: what it does, the bits of each argument (None for what the arguments have), and of its result.
WHOLE = {
    "and": (lambda a, b: [and_(a[0], b[0])], (1, 1), 1),
    "add": (add, (WORD, WORD), WORD),
    "sub": (sub, (WORD, WORD), WORD),
    "min": (lambda a, b: choose(less(a, b), a, b), (WORD, WORD), WORD),
    "lt": (lambda a, b: [less(a, b)], (WORD, WORD), 1),
    "le": (lambda a, b: [not_(less(b, a))], (WORD, WORD), 1),
    "eq": (lambda a, b: [equal(a, b)], (None, None), 1),
    "select": (lambda s, a, b: choose(s[0], a, b), (1, None, None), None),
}


class Lowering:
    def __init__(self, family, defs, supply=None):
        self.source, self.defs, self.supply = family, defs, supply
        self.family = gates.bits()
        self.module = frontend.Module(self.family)
        self.made, self.circuits = {}, {}

    def circuit(self, name):
        """The library's circuit of a float operation."""
        if name not in self.circuits:
            self.circuits[name] = kernels.include(self.module, name)
        return self.circuits[name]

    def define(self, f, n):
        """A definition of n wires."""
        return self.module.define(f, array(n))[0]

    def gate(self, n, code, given):
        """One operation: its definition and the type of its result."""
        name = FLOATS[code // 2 % ROOM] if code % 2 else CONTROL[code // 2 % len(CONTROL)]
        param = code // 2 // (ROOM if code % 2 else len(CONTROL))
        if name in ("const", "fconst", "flag"):
            w = 1 if name == "flag" else WORD
            return self.define(lambda x: constant(param, w), 0), ((1, w),)
        widths = [w for n, w in given for _ in range(n)]
        assert len(widths) == n, name
        if name in ("bit", "to32", "ceilDiv"):
            f = {"bit": lambda a: [a[param]] if param < len(a) else [zero()], "ceilDiv": lambda a: ceil_div(a, param),
                 "to32": lambda a: [zero()] * 16 + list(a[:16])}[name]
            wants, w = (WORD,), 1 if name == "bit" else WORD
            title = f"{name} {param}" if name != "to32" else name
        elif name in WHOLE:
            f, wants, w = WHOLE[name]
            wide = max(widths[1:] if name == "select" else widths)
            wants, w, title = [x or wide for x in wants], w or wide, name
        elif PRICES.get(name, (None,))[0]:
            d, size = self.circuit(PRICES[name][0])
            turn = -1 if name == "flt" else 1  # the library's circuit is for "greater than"
            f = lambda *a: list(here().bind(d, tuple(x for y in a[::turn] for x in y), array(size)))
            wants, w, title = (1 if name == "select" else WORD,) * n, 1 if size == 1 else WORD, name
        else:
            raise NotImplementedError(f"{name} stands for a part of a model, and has no circuit")

        def body(x):
            args, at = [], 0
            for have, want in zip(widths, wants):
                a, at = [x[i] for i in range(at, at + have)], at + have
                assert have <= want, f"{name} reads a number as a flag"
                args.append(word(*a, *[zero()] * (want - have)) if have < want else word(*a))
            out = list(f(*args))
            return tuple(out + [zero()] * (w - len(out)) if len(out) < w else out)

        @named(title)
        def call(x):
            return body(x)
        return self.define(lambda x: call(x), sum(widths)), ((1, w),)

    def lower(self, d, given):
        """The definition that does on bits what definition d does, for inputs of these types, and the type it returns."""
        key = d, given
        if key not in self.made:
            form, *f = self.defs[d]
            self.made[key] = getattr(self, {"prim": "gate", "circuit": "circuit_of"}.get(form, form))(*f, given) if form not in ("let", "ret") else (
                self.body(d, given))
        return self.made[key]

    def circuit_of(self, name, ins, outs, given):
        """A circuit of the library in its place. Each of its words is on one wire of the source: a bfloat16 as the float32
        it equals, whose low half is zero."""
        if name not in self.circuits:
            family, defs = self.supply(name)
            number, out = frontend.include(self.module, defs, tags=family.tags)
            self.circuits[name] = number, frontend.wires_of(out), out
        d, size, interface = self.circuits[name]
        assert size == sum(n * w for n, w in outs), name

        def main(x):
            words = views.whole(views.copy(widen(x.wires, given, ((count(given), WORD),))), (sum(n for n, _ in ins), WORD))  # an unused entry may be a flag
            at, pieces = 0, []
            for n, w in ins:
                pieces.append(views.wires(words[at:at + n, WORD - w:]))
                at += n
            made = here().bind(d, Array(sum(n * w for n, w in ins), 1, join(pieces)), array(size), interface).wires
            at, out, low = 0, [], zero() if any(w < WORD for _, w in outs) else None
            for n, w in outs:
                part = Wire(made.scope, frontend.cut(made.runs, at, at + n * w))
                blank = Wire(here(), ((low.runs[0][0], n * (WORD - w), 0),)) if w < WORD else None
                out.append(part if w == WORD else pack(views.beside([blank, part], n)))
                at += n * w
            return Array(WORD * sum(n for n, _ in outs), 1, join(out))
        return self.define(main, bits(given)), ((sum(n for n, _ in outs), WORD),)

    def annotate(self, tag, inner, given):
        d, out = self.lower(inner, given)
        return self.module.intern("annotate", self.family.tag(self.source.tags[tag]), d), out

    def widened(self, d, given, have, want):
        """A definition whose result is widened."""
        if have == want:
            return d

        def main(x):
            made = here().bind(d, x, array(bits(have))).wires
            return Array(bits(want), 1, widen(made, have, want))
        return self.define(main, bits(given))

    def branch(self, n, yes, no, given):
        """Both arms read every input, the test too. n is the test's place among them."""
        assert part(given, n, n + 1) == ((1, 1),), "a branch on a number"
        (y, a), (z, b) = self.lower(yes, given), self.lower(no, given)
        out = meet(a, b)
        return self.module.intern("branch", bits(part(given, 0, n)), self.widened(y, given, a, out), self.widened(z, given, b, out)), out

    def scan(self, n, step, given):
        kept = self.kept(step)
        carry, items = part(given, 0, kept), part(given, kept, count(given))
        each = count(items) // n if n else 0
        item = part(items, 0, each)
        assert times(n, item) == items, "the items of a scan have different types"
        while True:  # until the state's type is one the step returns
            d, out = self.lower(step, kinds(carry + item))
            after = meet(carry, part(out, 0, kept))
            if after == carry:
                break
            carry = after
        made = part(out, kept, count(out))
        want = kinds(carry + made)
        a, b = bits(carry), bits(item)
        d = self.widened(d, kinds(carry + item), out, want)

        # A scan's step reads a state and an item, and returns a state and a result.
        def one_step(state, x):
            both = here().bind(d, (state, x), array(bits(want)))
            return both[:a], both[a:]
        s, _ = self.module.define(one_step, array(a), array(b), layout=lambda s: ("sum", *map(frontend.flat, s[2])))
        loop = self.module.intern("scan", n, s)
        first = part(given, 0, kept)
        out = kinds(carry + times(n, made))
        # Core reads the result as a sum of the state and the array of results.
        whole = ("sum", ("axis", a), ("prod", ("axis", n), ("axis", bits(made))))

        def main(x):  # the state may start wider than it was given
            state, rest = x[:bits(first)], x[bits(first):]
            return here().bind(loop, (Array(a, 1, widen(state.wires, first, carry)), rest), array(bits(out)), whole)
        return self.define(main, bits(given)), out

    def kept(self, d):
        while self.defs[d][0] in ("let", "annotate"):
            d = self.defs[d][3 if self.defs[d][0] == "let" else 2]
        return frontend_size(self.defs[d][2][1])

    def body(self, d, given):
        result = []

        def main(x):
            env = [(0, *run, at) for run, at in zip(given, starts(given))]  # (first wire, how many, bits each, first bit)
            at = 0
            for i, (_, n, w, b) in enumerate(env):
                env[i], at = (at, n, w, b), at + n
            e = d
            while self.defs[e][0] == "let":
                _, inner, runs, e = self.defs[e]
                wires, kind = read(env, runs)
                new, out = self.lower(inner, kind)
                got = here().bind(new, wires, array(bits(out))).wires
                b = got.runs[0][0] if got.runs else 0
                for n, w in out:
                    env.append((at, n, w, b))
                    at, b = at + n, b + n * w
            assert self.defs[e][0] == "ret", self.defs[e][0]
            wires, kind = read(env, self.defs[e][3])
            result.append(kind)
            return Array(total(wires.runs), 1, wires)
        return self.define(main, bits(given)), result[0]


def frontend_size(s):
    if s[0] == "axis":
        return s[1]
    a, b = frontend_size(s[1]), frontend_size(s[2])
    return a * b if s[0] == "prod" else a + b


def starts(kind):
    at = 0
    for n, w in kind:
        yield at
        at += n * w


def read(env, runs):
    """The bits that runs of wires stand for, and their types."""
    import bisect
    firsts = [e[0] for e in env]
    known = env[-1][0] + env[-1][1] if env else 0
    for a, n, d, *more in runs:
        k, e = more or (1, 0)
        assert min(a, a + (n - 1) * d + (k - 1) * e) >= 0 and a + (n - 1) * d + (k - 1) * e < known, "a wire that does not exist"
    pieces, kind = [], []

    def along(a, n, d):
        """One run, cut where the type changes."""
        while n:
            first, size, w, b = env[bisect.bisect_right(firsts, a) - 1]
            k = min(n, (first + size - 1 - a) // d + 1) if d else n
            kind.append((k, w))
            pieces.append(piece(b, size * w, w, a - first, ((k, d),)))
            a, n = a + k * d, n - k

    def piece(b, room, w, a, axes):
        axes = [(n, d * w) for n, d in axes if n > 1] + ([(w, 1)] if w > 1 else [])
        out = []
        for n, d in axes:
            if out and out[-1][1] == n * d:
                out[-1] = out[-1][0] * n, d
            else:
                out.append((n, d))
        return views.regular(b + a * w, room - a * w, out)
    for a, n, d, *more in runs:
        k, e = more or (1, 0)
        first, size, w, b = env[bisect.bisect_right(firsts, a) - 1]
        if a + (n - 1) * d + (k - 1) * e < first + size:
            kind.append((n * k, w))
            pieces.append(piece(b, size * w, w, a - first, ((k, e), (n, d))))
        else:
            for i in range(k):
                along(a + i * e, n, d)
    return (join(pieces) if pieces else Wire(here(), ())), kinds(kind)


def widen(wires, have, want):
    """The same values, where some flags become numbers."""
    pieces, at, low = [], 0, None
    want = list(want)[::-1]
    for n, v in have:
        while n:
            m, w = want.pop()
            k = min(n, m)
            if v == w:
                pieces.append(Wire(wires.scope, frontend.cut(wires.runs, at, at + k * v)))
            else:
                low = low or zero()
                fill = Wire(here(), ((low.runs[0][0], w - v, 0),))
                for i in range(k):
                    pieces += [Wire(wires.scope, frontend.cut(wires.runs, at + i * v, at + (i + 1) * v)), fill]
            at, n = at + k * v, n - k
            if m > k:
                want.append((m - k, w))
    return join(pieces)


def lower(family, defs, given, supply=None):
    """The family and definitions of a program on bits, and the type of its result. `given` is the type of the inputs.
    `supply` gives the family and definitions of each circuit the program has a place for."""
    with frontend.BUILDING:
        assert frontend.MODULE is None, "a build inside a build"
        work = Lowering(family, defs, supply)
        frontend.MODULE = work.module
        try:
            d, out = work.lower(len(defs) - 1, kinds(given))
            return work.family, frontend.reachable(list(work.module.defs), d), out
        finally:
            frontend.MODULE = None
