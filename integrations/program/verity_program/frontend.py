"""Write a Verity program in Python, and save it as one of Core's program files.

Python only builds the program. It never reads, checks or runs one. Lean does that. A program is an ordinary function
of wires. Python loops and `if`s run while building. Control flow that depends on a wire uses `cond`,
`when`, `scan` and `loop`, whose bodies see only the wires passed to them.

    @record
    class Counter:
        total: Wire
        one: Wire

    @named("tick")
    def tick(c):
        c.total = gate("add", c.total, c.one)
        return c

    write(family, build(family, lambda c: loop(10, tick, c), Counter(1, 1)))
"""
import dataclasses
import functools
import itertools
import threading

import numpy as np


class Wire:
    """One wire, or an unstructured run of them. `runs` lists (start, count, stride), or (start, count, stride, rows, row
    stride) for equal runs at regular starts, such as a transpose."""

    def __init__(self, scope, runs):
        self.scope, self.runs = scope, runs


class Array:
    """`count` items of one shape, stored one after another. Items and slices are views."""

    def __init__(self, count, item, wires):
        self.count, self.item, self.wires = count, item, wires

    def __len__(self):
        return self.count

    def _part(self, start, stop):
        w = size(self.item)
        return Wire(self.wires.scope, cut(self.wires.runs, start * w, stop * w))

    def __getitem__(self, i):
        if isinstance(i, slice):
            start, stop, step = i.indices(self.count)
            assert step == 1 and start <= stop
            return Array(stop - start, self.item, self._part(start, stop))
        i = range(self.count)[i]
        return unpack(self.item, self._part(i, i + 1))

    def __setitem__(self, i, value):
        i = range(self.count)[i]
        assert shape(value) == self.item, "an item of another shape"
        self.wires = join([self._part(0, i), pack(value), self._part(i + 1, self.count)])


def concat(*arrays):
    assert len({repr(a.item) for a in arrays}) == 1, "arrays of different items"
    return Array(sum(len(a) for a in arrays), arrays[0].item, join([a.wires for a in arrays]))


def rotate(a, k):
    """Item i of the result is item i + k of the array."""
    k %= len(a)
    return concat(a[k:], a[:k])


def record(cls):
    """A class of named wires. Copies are cheap, and a body may assign to the fields of its own copy."""
    return dataclasses.dataclass(cls)


# Shapes: 1 is a wire, ("array", n, shape) and ("record", class, shapes) are structured.
def array(n, item=1):
    return ("array", n, shape(item))


def shape(tree):
    if isinstance(tree, (Wire, int)):
        assert tree == 1 or isinstance(tree, Wire) and total(tree.runs) == 1
        return 1
    if isinstance(tree, Array):
        return ("array", tree.count, tree.item)
    if isinstance(tree, tuple) and tree[:1] in (("array",), ("record",)):
        return tree
    if isinstance(tree, tuple):
        return ("record", tuple, tuple(shape(t) for t in tree))
    assert dataclasses.is_dataclass(tree), f"not a bundle of wires: {tree!r}"
    return ("record", type(tree), tuple(shape(getattr(tree, f.name)) for f in dataclasses.fields(tree)))


def size(s):
    return 1 if s == 1 else s[1] * size(s[2]) if s[0] == "array" else sum(map(size, s[2]))


def pack(tree):
    if isinstance(tree, Wire):
        return tree
    if isinstance(tree, Array):
        return tree.wires
    return join([pack(t) for t in (tree if isinstance(tree, tuple) else
                                   [getattr(tree, f.name) for f in dataclasses.fields(tree)])])


def unpack(s, wires):
    if s == 1:
        return wires
    if s[0] == "array":
        return Array(s[1], s[2], wires)
    parts, at = [], 0
    for t in s[2]:
        parts.append(unpack(t, Wire(wires.scope, cut(wires.runs, at, at + size(t)))))
        at += size(t)
    return tuple(parts) if s[1] is tuple else s[1](*parts)


def fill(s, wire):
    """Every position of a shape reads one wire."""
    s = shape(s)
    (start, _, _), = wire.runs
    return unpack(s, Wire(wire.scope, ((start, size(s), 0 if size(s) > 1 else 1),)))


# Runs of wires.
def total(runs):
    return sum(r[1] * (r[3] if len(r) > 3 else 1) for r in runs)


def cut(runs, start, stop):
    out = []
    for r in runs:
        size = total([r])
        i, j = max(start, 0), min(stop, size)
        start, stop = start - size, stop - size
        if i >= j:
            continue
        a, n, d, _, step = r if len(r) > 3 else (*r, 1, 0)
        (p, x), (q, y) = divmod(i, n), divmod(j, n)  # row and place in it
        if x or p == q:
            m = min(j, (p + 1) * n) - i
            out.append((a + p * step + x * d, m, d if m > 1 else 1))
            p += 1
        if p < q:
            out.append((a + p * step, n, d, q - p, step) if q - p > 1 else (a + p * step, n, d if n > 1 else 1))
        if y and p <= q:
            out.append((a + q * step, y, d if y > 1 else 1))
    return tuple(out)


def merge(runs):
    out = []
    for r in runs:
        if len(r) > 3 or out and len(out[-1]) > 3:
            out.append(r)
            continue
        a, n, d = r
        if out:
            b, m, e = out[-1]
            # A single wire has no stride of its own. Only join singles that repeat or are neighbours.
            step = e if m > 1 else d if n > 1 else a - b
            if a == b + m * step and (n == 1 or step == d) and (m > 1 or n > 1 or step in (0, 1)):
                out[-1] = (b, m + n, step)
                continue
        out.append((a, n, d))
    return tuple(out)


def join(parts):
    parts = [w for w in parts if w.runs]
    assert len({id(w.scope) for w in parts}) <= 1, "wires from two different bodies"
    return Wire(parts[0].scope if parts else None, merge(r for w in parts for r in w.runs))


# Core's shapes. The program's own interface keeps its structure. Inside, a bundle is one flat axis, because
# only its width and order matter there and a smaller shape is quicker to read.
def flat(s):
    return ("axis", size(s))


def layout(s):
    """An array is a product and a record is a sum."""
    if s == 1:
        return ("axis", 1)
    if s[0] == "array":
        return ("axis", s[1]) if s[2] == 1 else ("prod", ("axis", s[1]), layout(s[2]))
    parts = [layout(t) for t in s[2]]
    out = parts.pop() if parts else ("axis", 0)
    for p in reversed(parts):
        out = ("sum", p, out)
    return out


# Building. A body becomes a chain of `let`s ending in a `ret`.
@dataclasses.dataclass
class Family:
    """What the numbers in a file mean. `gates` are codes, taken with a parameter. `tags` name calls."""
    id: int
    gates: list
    tags: list

    def code(self, op, param):
        return self.gates.index(op) + len(self.gates) * param

    def tag(self, name):
        """The number of a name. A new one is added at the end."""
        if name not in self.tags:
            self.tags.append(name)
        return self.tags.index(name)


class Sum(tuple):
    """The interface after a step. A long body nests thousands of these on the left, too deep to compare as plain tuples."""
    def __new__(cls, x):
        self = super().__new__(cls, x)
        self.hash = tuple.__hash__(self)
        return self

    def __hash__(self):
        return self.hash

    def __eq__(self, other):
        a, b = self, other
        while isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) == 3 and a[0] == b[0] == "sum":
            if a is b:
                return True
            if a[2] != b[2]:
                return False
            a, b = a[1], b[1]
        return a == b


def folded(interface):
    """An interface read from a file, with the sums on its left as a `Sum`."""
    parts = []
    while interface[0] == "sum":
        parts.append(interface[2])
        interface = interface[1]
    for p in reversed(parts):
        interface = Sum(("sum", interface, p))
    return interface


def wires_of(interface):
    """How many wires an interface has."""
    total = 0
    while interface[0] == "sum":
        total += wires_of(interface[2])
        interface = interface[1]
    return total + (interface[1] if interface[0] == "axis" else wires_of(interface[1]) * wires_of(interface[2]))


class Scope:
    def __init__(self, interface, wires):
        self.interface, self.wires, self.body = interface, wires, []

    def refs(self, tree):
        wires = pack(tree)
        assert not wires.runs or wires.scope is self, "a body used a wire that was not passed to it"
        return wires.runs

    def bind(self, d, args, out, interface=None):
        """Run a definition on these wires and append its results, which have shape `out`."""
        self.body.append((d, self.refs(args)))
        self.interface, start, n = Sum(("sum", self.interface, interface or flat(out))), self.wires, size(out)
        self.wires += n
        return unpack(out, Wire(self, ((start, n, 1),) if n else ()))


class Module:
    def __init__(self, family):
        self.family, self.defs, self.scopes, self.listed = family, {}, [], []

    def intern(self, *d):
        """Equal definitions are stored once."""
        return self.defs.setdefault(d, len(self.defs))

    def defs_list(self):
        """The definitions by number."""
        for d in itertools.islice(self.defs, len(self.listed), None):
            self.listed.append(d)
        return self.listed

    def define(self, f, *shapes, layout=flat):
        s = ("record", tuple, shapes)
        scope = Scope(layout(s), size(s))
        self.scopes.append(scope)
        args, at = [], 0
        for s in shapes:
            args.append(unpack(s, Wire(scope, ((at, size(s), 1),) if size(s) else ())))
            at += size(s)
        out = f(*args)
        self.scopes.pop()
        d = self.intern("ret", scope.interface, layout(shape(out)), scope.refs(out))
        for body, wires in reversed(scope.body):
            d = self.intern("let", body, wires, d)
        return d, shape(out)


MODULE = None
BUILDING = threading.RLock()


def here():
    return MODULE.scopes[-1]


def gate(op, *args, param=0):
    """Apply one gate. It makes one wire."""
    return here().bind(MODULE.intern("prim", len(args), MODULE.family.code(op, param)), args, 1)


def named(name):
    """A call to this function can be found by name in the program and in its circuit."""
    def wrap(f):
        @functools.wraps(f)
        def call(*args):
            d, out = MODULE.define(f, *map(shape, args))
            return here().bind(MODULE.intern("annotate", MODULE.family.tag(name), d), args, out)
        return call
    return wrap


def cond(test, yes, no, *args):
    """Run one of two bodies on the same wires. Their results have the same shape."""
    (y, out), (n, other) = (MODULE.define(lambda _, *a: f(*a), 1, *map(shape, args)) for f in (yes, no))
    assert out == other, "the arms return different shapes"
    return here().bind(MODULE.intern("branch", 0, y, n), (test, *args), out)


def when(test, f, state):
    return cond(test, f, lambda s: s, state)


def unless(test, f, state):
    return cond(test, lambda s: s, f, state)


def scan(f, state, items):
    """Thread a state through one call per item. Returns the last state and the array of results."""
    carry = shape(state)
    # Core reads a step as a sum of the state and one item.
    step, out = MODULE.define(f, carry, items.item, layout=lambda s: ("sum", *map(flat, s[2])))
    after, made = out[2]
    assert after == carry, "a scan's state changed shape"
    return here().bind(MODULE.intern("scan", len(items), step), (state, items),
                       ("record", tuple, (carry, ("array", len(items), made))),
                       ("sum", flat(carry), ("prod", ("axis", len(items)), flat(made))))


def scan_with(f, shared, state, items):
    """As scan, for a body that also reads values it cannot change: f(shared, state, item)."""
    def body(s, x):
        state, out = f(*s, x)
        return (s[0], state), out
    (_, state), out = scan(body, (shared, state), items)
    return state, out


def loop(n, f, state):
    nothing = Array(n, ("record", tuple, ()), Wire(None, ()))
    return scan(lambda s, _: (f(s), ()), state, nothing)[0]


def build(family, f, *inputs):
    """The program's definitions. The last one is the program."""
    global MODULE
    with BUILDING:
        assert MODULE is None, "a build inside a build"
        MODULE = Module(family)
        try:
            main, _ = MODULE.define(f, *map(shape, inputs), layout=layout)
            defs = list(MODULE.defs)
            assert main == len(defs) - 1
            return defs
        finally:
            MODULE = None


def inside(d):
    """Where a definition holds the numbers of others."""
    return {"let": (1, 3), "branch": (2, 3), "scan": (2,), "annotate": (2,)}.get(d[0], ())


def reachable(defs, root):
    """The definitions that one needs, renumbered. It comes last."""
    need = {root}
    for i in range(root, -1, -1):
        if i in need:
            need.update(defs[i][j] for j in inside(defs[i]))
    number = {d: i for i, d in enumerate(sorted(need))}
    return [tuple(number[x] if j in inside(defs[d]) else x for j, x in enumerate(defs[d])) for d in number]


def include(module, defs, gates=None, tags=()):
    """Add a saved program to a module. Its gates keep their codes unless `gates` gives this module's operation and
    parameter for each. Its calls' names are `tags`. Gives its number there, and the interface of its outputs."""
    number = []
    for form, *f in defs:
        if form == "prim" and gates:
            f = f[0], module.family.code(*gates[f[1]])
        elif form in ("let", "branch"):
            f = [number[x] if j in inside((form, *f)) else x for j, x in enumerate(f, 1)]
        elif form == "scan":
            f = f[0], number[f[1]]
        elif form == "annotate":
            f = module.family.tag(tags[f[0]]), number[f[1]]
        elif form == "ret":
            f = folded(f[0]), *f[1:]
        number.append(module.intern(form, *f))
    end = defs[-1]
    while end[0] in ("let", "annotate"):
        end = defs[end[3 if end[0] == "let" else 2]]
    return number[-1], ("axis", 1) if end[0] == "prim" else end[2]


def call(defs, args, out, gates=None, tags=()):
    """Run a saved program here. Its results have shape `out`."""
    d, interface = include(MODULE, defs, gates, tags)
    assert wires_of(interface) == size(out), "a saved program of another size"
    return here().bind(d, args, out, interface)


def write(family, defs):
    """Core's program file, version 2: `verity/circuits/README.md`, "Saving a program"."""
    bits, done = bytearray(), bytearray()  # one byte for each bit not yet packed, and the packed ones

    def number(n):
        while n:
            bits.extend((1, (n - 1) & 1))
            n = (n - 1) // 2
        bits.append(0)

    def wires(runs):
        slices = rows(runs)
        number(len(slices))
        for first, count, stride, repeat, step in slices:
            for n in (first, count, stride) if repeat == 1 else (first, 0, count, stride, repeat, step):
                number(n)

    def interface(s):
        left = [s]  # a long body's interface is too deep to recurse into
        while left:
            s = left.pop()
            bits.extend((0,) if s[0] == "axis" else (1, int(s[0] == "prod")))
            number(s[1]) if s[0] == "axis" else left.extend((s[2], s[1]))
    for n in (2, family.id, len(defs)):
        number(n)
    for form, *fields in defs:
        number(["prim", "ret", "let", "branch", "scan", "annotate"].index(form))
        for x in fields:
            number(x) if isinstance(x, int) else interface(x) if x and isinstance(x[0], str) else wires(x)
        if len(bits) > 1 << 20:
            whole = len(bits) // 8 * 8
            done += packed(bits[:whole])
            del bits[:whole]
    return bytes(done + packed(bits))


def packed(bits):
    """Bits, one a byte, as bytes, lowest first."""
    return np.packbits(np.frombuffer(bits, np.uint8), bitorder="little").tobytes()


def rows(runs):
    """Runs of one length and stride at regular starts, as (first, count, stride, rows, row stride). A transpose is one."""
    out = []
    for r in runs:
        if not r[1]:  # no wires, and a count of zero says that a row follows
            continue
        if len(r) > 3:
            out.append(r)
            continue
        a, n, d = r
        if out and out[-1][1:3] == (n, d):
            first, _, _, k, step = out[-1]
            if a - first == k * step if k > 1 else a >= first:
                out[-1] = (first, n, d, k + 1, step if k > 1 else a - first)
                continue
        out.append((a, n, d, 1, 0))
    return out


def labels(s, at=""):
    """A name for each wire of a shape, in order."""
    s = shape(s)
    if s == 1:
        return [at]
    if s[0] == "array":
        return [l for i in range(s[1]) for l in labels(s[2], f"{at}[{i}]")]
    names = range(len(s[2])) if s[1] is tuple else [f.name for f in dataclasses.fields(s[1])]
    return [l for k, t in zip(names, s[2]) for l in labels(t, f"{at}.{k}" if at else str(k))]


def read(data):
    """The family number and definitions of a program file: the inverse of `write`."""
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little").tobytes()
    at = 0

    def bit():
        nonlocal at
        at += 1
        return bits[at - 1]

    def number():
        n, scale = 0, 1
        while bit():
            n += scale * (1 + bit())
            scale *= 2
        return n

    def wires():
        out = []
        for _ in range(number()):
            first, count = number(), number()
            if count:
                out.append((first, count, number()))
            else:
                count, stride, repeat, step = number(), number(), number(), number()
                out.append((first, count, stride, repeat, step))
        return tuple(out)

    def interface():
        # Prefix order, read without recursion: a long body's interface is deep.
        stack, done = [], None
        while True:
            if bit():
                stack.append(["prod" if bit() else "sum"])
                continue
            done = ("axis", number())
            while stack:
                stack[-1].append(done)
                if len(stack[-1]) < 3:
                    break
                done = tuple(stack.pop())
            else:
                return done
    version, family, count = number(), number(), number()
    if version != 2:
        raise ValueError(f"program file version {version}, not 2")
    fields = {0: ("n", "n"), 1: ("i", "i", "w"), 2: ("n", "w", "n"), 3: ("n", "n", "n"), 4: ("n", "n"), 5: ("n", "n")}
    forms = ["prim", "ret", "let", "branch", "scan", "annotate"]
    defs = []
    for _ in range(count):
        tag = number()
        defs.append((forms[tag], *({"n": number, "i": interface, "w": wires}[f]() for f in fields[tag])))
    return family, defs
