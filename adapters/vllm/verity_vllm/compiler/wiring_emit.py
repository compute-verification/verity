"""How a step's wiring is written (`program.predict.wiring` is how one is read): integer forms over the step's parameters
and a loop's row (`Lin`), a call's place and the reads of its result, and the emitter (`Emit`), which states calls in
sections, the rows of a run as a loop and a choice between as many calls as a condition."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["At", "Emit", "Lin", "Place", "Read", "Rep", "Row", "Rows", "Run", "Unwired", "by_run", "in_loop", "per_row", "pid"]

_TOKEN_KEYS = re.compile(r"(?<=[{,])(\w+)=[^,{}]*")


class Unwired(Exception):
    """A step whose wires this does not state, and why."""


class Lin:
    """An integer linear form over names: the step's parameters ``p<i>``, a loop's row ``i``."""
    __slots__ = ("terms", "const")

    def __init__(self, terms: Mapping[str, int] | None = None, const: int = 0) -> None:
        self.terms = {k: v for k, v in (terms or {}).items() if v}
        self.const = int(const)

    @staticmethod
    def of(x: Lin | int | str) -> Lin:
        if isinstance(x, Lin):
            return x
        return Lin({x: 1}) if isinstance(x, str) else Lin(None, x)

    @staticmethod
    def _made(terms: dict[str, int], const: int) -> Lin:
        out = Lin.__new__(Lin)
        out.terms, out.const = terms, const
        return out

    def __add__(self, o: Lin | int | str) -> Lin:
        if isinstance(o, int):
            return self if not o else Lin._made(self.terms, self.const + o)
        o = Lin.of(o)
        if not o.terms:
            return Lin._made(self.terms, self.const + o.const)
        terms = dict(self.terms)
        for k, v in o.terms.items():
            terms[k] = terms.get(k, 0) + v
        return Lin(terms, self.const + o.const)

    __radd__ = __add__

    def __neg__(self) -> Lin:
        return Lin._made({k: -v for k, v in self.terms.items()}, -self.const)

    def __sub__(self, o: Lin | int | str) -> Lin:
        if isinstance(o, int):
            return self + -o
        return self + -Lin.of(o)

    def __rsub__(self, o: Lin | int | str) -> Lin:
        return Lin.of(o) - self

    def __mul__(self, k: int) -> Lin:
        return Lin({n: v * k for n, v in self.terms.items()}, self.const * k)

    __rmul__ = __mul__

    def __eq__(self, o: object) -> bool:
        if isinstance(o, int):
            return not self.terms and self.const == o
        return isinstance(o, Lin) and self.key() == Lin.of(o).key()  # type: ignore[arg-type]

    def __hash__(self) -> int:
        return hash(self.key())

    def key(self) -> tuple:
        return (tuple(sorted(self.terms.items())), self.const)

    def sub(self, name: str, value: Lin | int) -> Lin:
        """This with ``name`` the form ``value``."""
        k = self.terms.get(name, 0)
        if not k:
            return self
        rest = Lin({n: v for n, v in self.terms.items() if n != name}, self.const)
        return rest + Lin.of(value) * k

    def without(self, name: str) -> tuple[Lin, Lin]:
        """(this but its ``name`` term, that term)."""
        k = self.terms.get(name, 0)
        return Lin({n: v for n, v in self.terms.items() if n != name}, self.const), Lin({name: k})

    def text(self) -> str:
        out = ""
        for n, v in sorted(self.terms.items()):
            mag = n if abs(v) == 1 else f"{abs(v)}*{n}"
            out += ("-" if v < 0 else "+" if out else "") + mag
        if self.const or not out:
            out += f"{self.const:+d}" if out else str(self.const)
        return out

    def value(self) -> int | str:
        """As a wiring writes a number: an integer, or ``$(e)``."""
        return self.const if not self.terms else f"$({self.text()})"

    def __repr__(self) -> str:
        return f"Lin({self.text()})"


def pid(need: Any, **exprs: Lin | int | str) -> str:
    """``need``'s id with each named static the expression in its place."""
    if need.gap:
        raise Unwired(f"a call no Definition states: {need.route} {need.id} ({need.gap})")

    def hole(e: Lin | int | str) -> str:
        return f"$({e.text() if isinstance(e, Lin) else e})"
    return _TOKEN_KEYS.sub(lambda m: f"{m.group(1)}={hole(exprs[m.group(1)])}" if m.group(1) in exprs else m.group(0), need.id)


@dataclass(frozen=True)
class At:
    """A call's place: its section and its position in the step (a form over the parameters and a loop's row)."""
    sec: int
    pos: Lin

    def __add__(self, k: Lin | int) -> At:
        return At(self.sec, self.pos + k)


class Read:
    """A read of the result of the call at ``at`` from ``base``, ``count`` leaves (``shape``: `check.match.recorded`'s)."""
    __slots__ = ("at", "base", "count", "shape")

    def __init__(self, at: At, base: int, count: Lin | int, shape: tuple = ()) -> None:
        self.at, self.base, self.count, self.shape = at, base, count, shape


class Rows:
    """``parts`` results of consecutive calls from the call at ``first``, ``count`` leaves from ``base`` each."""
    __slots__ = ("first", "parts", "base", "count")

    def __init__(self, first: At, parts: Lin, base: int, count: int) -> None:
        self.first, self.parts, self.base, self.count = first, parts, base, count


class Rep:
    """``sources`` (reads over a row ``j``) for each of ``n`` rows ``j``."""
    __slots__ = ("n", "sources")

    def __init__(self, n: Lin, sources: Sequence[Any]) -> None:
        self.n, self.sources = n, sources


class Emit:
    """The step's calls as segments: each section's units, the numbers before the section and weights its args, the rows of a
    request's run a loop."""

    def __init__(self, world: int) -> None:
        self.world = world
        self.n = Lin()
        self.sec = -1
        self.start = Lin()
        self.sections: list[tuple[list, list]] = []
        self.units: list[list] = []
        self.args: list[int | str] = []
        self.keys: dict[tuple[str, Any], int] = {}
        self.measuring = 0
        self.counted = 0

    def section(self) -> None:
        if self.units:
            self.sections.append((self.units, self.args))
        self.units, self.args, self.keys, self.start, self.sec = [], [], {}, self.n, self.sec + 1

    def arg(self, kind: str, value: Lin | int) -> str:
        v = Lin.of(value)
        i = self.keys.get((kind, v.key()))
        if i is None:
            i = self.keys[(kind, v.key())] = len(self.args)
            self.args.append(v.value())
        return f"a{i}"

    def back(self, at: At) -> Lin | str:
        """The calls back from the call being stated to the call at ``at``: within the section a form, else the section's
        argument for the calls from ``at`` to the section's first, row terms aside, and the calls since."""
        if at.sec == self.sec:
            return self.n - at.pos
        rest, i = (self.start - at.pos).without("i")
        rest, j = rest.without("j")
        return f"{self.arg('back', rest)}+({(self.n - self.start + i + j).text()})"

    @staticmethod
    def num(e: Lin | str | int) -> int | str:
        return f"$({e})" if isinstance(e, str) else Lin.of(e).value()

    def read(self, s: Any) -> Any:
        if isinstance(s, Read):
            return ["n", self.num(self.back(s.at)), s.base, self.num(s.count), list(s.shape)]
        if isinstance(s, Rows):
            return ["rows", self.num(self.back(s.first)), self.num(s.parts), s.base, s.count]
        if isinstance(s, Rep):
            return ["each", "j", self.num(s.n), [self.read(x) for x in s.sources]]
        if isinstance(s, tuple) and s[0] == "w":
            _, base, count, shape, more = s
            a = self.arg("w", base)
            return ["w", f"$({a}+{more})" if more else f"$({a})", count, json.loads(json.dumps(shape))]
        if isinstance(s, tuple) and s[0] == "wx":
            return ["w", self.num(s[1]), s[2], []]
        if isinstance(s, tuple) and s[0] == "ring":
            _, own, n, merged = s
            return ["ring", self.read(own), n, self.world, merged]
        return s

    def call(self, did: str, site: str, *ops: Sequence[Any], count: Lin | int = 1) -> At:
        at = At(self.sec, self.n)
        count = Lin.of(count)
        if self.measuring:
            if count.terms:
                raise ValueError("a loop's body holds calls of fixed counts")
            self.counted += count.const
        elif count != 0:
            self.units.append([did, site, [[self.read(s) for s in op] for op in ops], self.num(count)])
        self.n = self.n + count
        return at

    def measure(self, body: Callable[[], None]) -> int:
        """The calls ``body`` states, stating none."""
        n, counted = self.n, self.counted
        self.measuring += 1
        self.counted = 0
        try:
            body()
            return self.counted
        finally:
            self.measuring -= 1
            self.n, self.counted = n, counted

    def cond(self, cond: str, then: Callable[[], None], other: Callable[[], None]) -> None:
        """``then``'s calls where the expression ``cond`` is not 0, else ``other``'s (as many)."""
        B = self.measure(then)
        if self.measure(other) != B:
            raise ValueError("a condition's branches state as many calls")
        if self.measuring:
            self.counted += B
            self.n = self.n + B
            return
        start, units = self.n, self.units
        self.units = []
        then()
        a, self.units, self.n = self.units, [], start
        other()
        b, self.units = self.units, units
        self.units.append(["if", f"$({cond})", a, b])
        self.n = start + B

    def each(self, count: Lin, body: Callable[[], None]) -> Lin:
        """``body``, the calls of row ``i``, for ``count`` rows; the place of the first row's first call."""
        B = self.measure(body)
        start = self.n
        units, self.units = self.units, []
        self.n = start + Lin({"i": B})
        body()
        if self.n != start + Lin({"i": B}) + B:
            raise ValueError("a loop's body states the calls it measured")
        inner, self.units = self.units, units
        if count != 0:
            self.units.append(["each", "i", self.num(count), inner])
        self.n = start + count * B
        return start


@dataclass(frozen=True)
class Run:
    """A request's rows of one kind: the request ``r``, its first row's index in the request ``first`` and in the pass
    ``prefix``, ``count`` rows, ``long`` past TOPK keys."""
    r: int
    first: Lin
    prefix: Lin
    count: Lin
    long: bool


@dataclass(frozen=True)
class Row:
    """Row ``i`` of ``run``."""
    run: Run
    i: Lin

    @property
    def g(self) -> Lin:
        return self.run.prefix + self.i

    @property
    def j(self) -> Lin:
        return self.run.first + self.i


Place = Callable[[Row], At]


def per_row(at: At) -> Place:
    """Calls one a row of the pass from ``at``."""
    return lambda row: at + row.g


def by_run(places: Mapping[Run, Place]) -> Place:
    """A row where its run's place has it."""
    return lambda row: places[row.run](row)


def in_loop(places: Mapping[Run, Callable[[Lin], At]]) -> Place:
    """A call of a loop's body: row i of a run where its run's loop places it."""
    return lambda row: places[row.run](row.i)
