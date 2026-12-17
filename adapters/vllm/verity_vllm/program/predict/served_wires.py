"""The wires of a step of the served engine `program.predict.served_needs.ServedNeeds` counts: every call of the step in the
order the fold names them (`observe.fold`), its site, and where each of its operands is read from, stated as a
`program.predict.wiring` wiring of segments and the step's parameters.

A step's wiring is fixed by its shape (`ServedWires.shape`): its launches, each request's kind (a decoding request's one
verified token and k drafts, or a prompt's rows), and which kinds of row it holds; its requests' positions, row counts and
kept rows are its parameters (`ServedWires.params`), so a step's wires do not grow with its rows.  A request's rows are one
or two runs, those of at most TOPK keys and those past it, each stated once as a loop over its rows (``each``); a row past
TOPK selects its keys at its class, its keys rounded up to a multiple of TOPK, its rows padded to the class unless they
fill it (``if``), and a row of at most TOPK keys takes them all; a prompt's first chunk alone in its step with no row past TOPK is a dense prefill, each row's ragged MHA over the
chunk's rows so far; a prompt's chunk whose logits exceed the indexer's buffer (`LOGITS_ELEMS`) is scored a group of rows
at a time, each group's logits ahead of its rows' top-k.  A launch past the fused all-reduce norm's reduces its pass's rows and adds and normalizes its
launch's apart; at one rank there is no collective, layer 0's input norm is fused into the embedding and each residual
norm adds and normalizes its launch's rows.  A segment is one section of the step, a decoder layer of the target, the target's embedding or
head, a draft pass: the layers of one kind are one segment, their weights and what they read of the layers before them its
arguments.

Every weight a call reads, the draft layer's included, is a registered field (`registered_weight_fields`).  A carried value
(``["h"]``) is read only where no call of the step wrote what it reads: the decoding requests' tokens the embedding looks up
and the tokens the draft layer's first pass embeds (the step before sampled them, or the engine's buffers hold them), the
drafts the acceptance verifies, the cache's rows of the keys before a request's first row of the step (the steps before
wrote them), and a launch's padding rows where the calls before them ran on the pass's rows alone (what the buffers held).
A call is named as the fold names it: with its row's position where its pattern attributes its rows or its rows are the
step's or its logits rows', and the draft layer's calls with their layer where the fold's hint carries it.  A step this
states no wires for has its reason (`ServedWires.refusal`).
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verity.circuits.ops.prims import const
from verity.circuits.types import Array, RecordType, Type

from .served_needs import (
    CACHE_BITS,
    EH_NORM_WARPS,
    INDEXER_K_EPS,
    Q_SCALE,
    TOPK,
    Request,
    ServedNeeds,
)
from .step_needs import Need
from .wiring import named

__all__ = ["ServedWires", "registered_weight_fields", "weight_fields"]

#: a carried value: what no call of the step wrote (the module's docstring says which)
H_ = ["h"]
#: the draft layer's calls whose fold hint carries their layer
DRAFT_LAYERED = frozenset({"eh_proj", "input_layernorm", "fused_qkv_a_proj", "wk_weights_proj", "q_b_proj", "W_UK_T", "wq_b",
                           "W_UV", "o_proj", "kv_b_proj", "post_attention_layernorm", "norm"})
#: the calls whose pattern attributes each of their rows to its position (the others are named with it where their rows
#: are the step's or its logits rows')
ATTRIBUTED = frozenset({"q_a_layernorm", "mqa_q", "indexer_q", "indexer_k", "mqa", "topk", "topk_mask", "topk_settings",
                        "sparse_mla_rows", "sparse_mla", "W_UV", "fused_allreduce_rms_norm", "gate", "routed", "all_reduce", "accept",
                        "all_gather"})
#: vLLM's VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: a launch of at most this many rows runs its shared experts on the aux
#: stream, ahead of the routed experts' gate in the log; a larger one routes first
SHARED_STREAM_ROWS = 256
#: vLLM's VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (512) in fp32 logits: a prompt's chunk of T keys scores at most this many over T of
#: its rows at a time, each such group's logits ahead of its rows' top-k
LOGITS_ELEMS = 512 * 2**20 // 4
_TOKEN_KEYS = re.compile(r"(?<=[{,])(\w+)=[^,{}]*")


class Unwired(Exception):
    """A step whose wires this does not state, and why."""


def weight_fields(t: Type) -> dict[str, tuple[int, int]]:
    """Each leaf field of the registered weights' type ``t`` by its dotted path (``layers.3.w13``), with its first leaf and
    its leaves."""
    out: dict[str, tuple[int, int]] = {}

    def walk(t: Type, base: int, path: tuple[str, ...]) -> None:
        if isinstance(t, RecordType):
            for name, ft in t.fields:
                walk(ft, base, (*path, name))
                base += ft.leaves
        elif isinstance(t, Array) and isinstance(t.elem, RecordType):
            for i in range(t.n):
                walk(t.elem, base + i * t.elem.leaves, (*path, str(i)))
        else:
            out[".".join(path)] = (base, t.leaves)
    walk(t, 0, ())
    return out


def registered_weight_fields(phi: Any, kv_cache_dtype: str) -> dict[str, tuple[int, int]]:
    """`weight_fields` of the weights φ registers, as the fold lays them out (`observe.fold.fold.weights_type_of`, its
    block-FP8 scales in the target's layout)."""
    from verity_vllm.observe.fold import fold as F
    from verity_vllm.observe.fold.profiles.generic import build_profile
    profile = build_profile(str(phi.model.get("role") or phi.model.get("repo")), int(phi.tp["world"]), hf_config=dict(phi.hf_config),
                            repo=phi.model.get("repo"), revision=phi.model.get("revision"), kv_cache_dtype=kv_cache_dtype)
    config = dict(profile.config or {})
    layout = F._targets().fp8_weight_scale_layout(phi.target_profile())
    if config.get("FP8_BLOCK") and layout != "f32_blocks":
        config["FP8_WEIGHT_SCALES"] = layout
    return weight_fields(F.weights_type_of(profile, config))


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


def _pid(need: Need, **exprs: Lin | int | str) -> str:
    """``need``'s id with each named static the expression in its place."""
    if need.gap:
        raise Unwired(f"a call no Definition states: {need.route} {need.id} ({need.gap})")

    def hole(e: Lin | int | str) -> str:
        return f"$({e.text() if isinstance(e, Lin) else e})"
    return _TOKEN_KEYS.sub(lambda m: f"{m.group(1)}={hole(exprs[m.group(1)])}" if m.group(1) in exprs else m.group(0), need.id)


@dataclass(frozen=True)
class _At:
    """A call's place: its section and its position in the step (a form over the parameters and a loop's row)."""
    sec: int
    pos: Lin

    def __add__(self, k: Lin | int) -> _At:
        return _At(self.sec, self.pos + k)


class _N:
    """A read of the result of the call at ``at`` from ``base``, ``count`` leaves (``shape``: `check.match.recorded`'s)."""
    __slots__ = ("at", "base", "count", "shape")

    def __init__(self, at: _At, base: int, count: Lin | int, shape: tuple = ()) -> None:
        self.at, self.base, self.count, self.shape = at, base, count, shape


class _Rows:
    """``parts`` results of consecutive calls from the call at ``first``, ``count`` leaves from ``base`` each."""
    __slots__ = ("first", "parts", "base", "count")

    def __init__(self, first: _At, parts: Lin, base: int, count: int) -> None:
        self.first, self.parts, self.base, self.count = first, parts, base, count


class _Rep:
    """``sources`` (reads over a row ``j``) for each of ``n`` rows ``j``."""
    __slots__ = ("n", "sources")

    def __init__(self, n: Lin, sources: Sequence[Any]) -> None:
        self.n, self.sources = n, sources


class _Emit:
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

    def back(self, at: _At) -> Lin | str:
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
        if isinstance(s, _N):
            return ["n", self.num(self.back(s.at)), s.base, self.num(s.count), list(s.shape)]
        if isinstance(s, _Rows):
            return ["rows", self.num(self.back(s.first)), self.num(s.parts), s.base, s.count]
        if isinstance(s, _Rep):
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

    def call(self, did: str, site: str, *ops: Sequence[Any], count: Lin | int = 1) -> _At:
        at = _At(self.sec, self.n)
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
class _Run:
    """A request's rows of one kind: the request ``r``, its first row's index in the request ``first`` and in the pass
    ``prefix``, ``count`` rows, ``long`` past TOPK keys."""
    r: int
    first: Lin
    prefix: Lin
    count: Lin
    long: bool


@dataclass(frozen=True)
class _Row:
    """Row ``i`` of ``run``."""
    run: _Run
    i: Lin

    @property
    def g(self) -> Lin:
        return self.run.prefix + self.i

    @property
    def j(self) -> Lin:
        return self.run.first + self.i


Place = Callable[[_Row], _At]


def _wide(at: _At) -> Place:
    """Calls one a row of the pass from ``at``."""
    return lambda row: at + row.g


def _by_run(places: Mapping[_Run, Place]) -> Place:
    """A row where its run's place has it."""
    return lambda row: places[row.run](row)


def _looped(places: Mapping[_Run, Callable[[Lin], _At]]) -> Place:
    """A call of a loop's body: row i of a run where its run's loop places it."""
    return lambda row: places[row.run](row.i)


@dataclass(frozen=True)
class Shape:
    """What fixes a step's wiring (`ServedWires.shape`): its launch and its later passes', each request's flags, whether the
    launch, the later launch and the request count are the step's rows or its logits rows, whether its attention is a
    dense prefill's, and how many groups of rows its indexer scores one after another (`ServedWires.groups`)."""
    launch: int
    later: int
    requests: tuple[tuple[bool, bool, bool, bool, bool, bool], ...]
    named: tuple[bool, bool, bool]
    dense: bool
    groups: int


class ServedWires:
    """The wires of ``served``'s steps over the registered weights' fields ``fields`` (`weight_fields`)."""

    def __init__(self, served: ServedNeeds, fields: Mapping[str, tuple[int, int]]) -> None:
        self.s, self.f = served, fields
        self._wirings: dict[Shape, tuple[list, dict[str, list]]] = {}

    def refusal(self, requests: Sequence[Request], launch: int) -> str | None:
        """Why a step of ``requests`` at ``launch`` has no wires stated, or None."""
        from verity_vllm.definitions.registry import tp_allreduce as AR
        s = self.s
        if not requests:
            return "a step of no request"
        if any(r.drafts not in (0, s.k) or r.drafts and r.rows != s.k + 1 for r in requests):
            return "a request that is neither one verified token and its k drafts nor a prompt's rows"
        if any(r.drafts and r.kept is None for r in requests):
            return "a request whose kept rows the advice does not state (a finishing request's)"
        if any(not r.greedy for r in requests):
            return "a request that does not sample greedily"
        first = [max(r.start + 1, TOPK + 1) for r in requests if r.start + r.rows > TOPK][:1]
        if self.groups(requests) > 1:
            first = [requests[0].start + 1 + g * self.group_rows(requests[0]) for g in range(self.groups(requests))]
        later = [T for r in requests if (T := r.start + (r.kept if r.drafts and r.kept is not None else r.rows)) > TOPK][:1]
        if any(T % TOPK == 0 for T in first + later):
            return (f"a pass (or a group of rows its indexer scores at once) whose first row past {TOPK} keys fills its class, "
                    "before which the fold states the top-k's or the concentrator's padding row")
        if any(self.groups([r]) > 1 for r in requests) and (len(requests) > 1 or requests[0].start + 1 <= TOPK):
            return ("a prompt's chunk whose indexer scores its rows in groups, beside other requests or with rows of at most "
                    f"{TOPK} keys, whose wires are not stated")
        if self.dense(requests) and (len(requests) > 1 or requests[0].start):
            return "a dense prefill beside other requests or after its prompt's first chunk, whose wires are not stated"
        device = (s.tp.compute_capability, s.tp.num_sms)
        if s.launch(len(requests)) > AR.fused_max_tokens(s.H, s.world, device):
            return "a later draft pass's launch past the fused all-reduce norm's, whose wires are not stated"
        return None

    def dense(self, requests: Sequence[Request]) -> bool:
        """Whether a step's attention is a dense prefill's: it holds a prompt's chunk and no row past TOPK keys."""
        prefills = [r for r in requests if r.rows > self.s.k + 1]
        return bool(prefills) and max(r.start + r.rows for r in prefills) <= TOPK

    def group_rows(self, r: Request) -> int:
        """The rows of a prompt's chunk its indexer scores at a time: as many as fit `LOGITS_ELEMS` over its keys."""
        return LOGITS_ELEMS // (r.start + r.rows)

    def groups(self, requests: Sequence[Request]) -> int:
        """How many groups of rows a step's one prompt chunk's indexer scores one after another (1 for any other step)."""
        prefills = [r for r in requests if r.rows > self.s.k + 1]
        if len(prefills) != 1 or self.dense(requests):
            return 1
        return -(-prefills[0].rows // self.group_rows(prefills[0]))

    def shape(self, requests: Sequence[Request], launch: int) -> Shape:
        """A step's shape: its launches; each request whether it drafts, has keys before its rows, has rows of at most
        TOPK keys and rows past it, is one row, and the row its later draft passes continue from is past TOPK; and which of its launch, later launch and request count are its rows' or its logits
        rows' count (the fold names calls of that many rows with their positions)."""
        q, R = len(requests), sum(r.rows for r in requests)
        logits = sum(r.drafts + 1 for r in requests)
        later = self.s.launch(q)
        reqs = []
        for r in requests:
            cont = r.start + (r.kept if r.drafts else r.rows)
            reqs.append((bool(r.drafts), r.start > 0, r.start + 1 <= TOPK, r.start + r.rows > TOPK, r.rows == 1, cont > TOPK))
        return Shape(int(launch), later, tuple(reqs), (launch in (R, logits), later in (R, logits), q in (R, logits)),
                     self.dense(requests), self.groups(requests))

    def params(self, requests: Sequence[Request], launch: int) -> list[int]:
        """A step's parameters: its launch, its later passes' launch, the sparse MLA's CTAs a row of its first passes and of
        its later ones, then each request's start, rows and the rows its later passes continue past (its kept rows, a
        prompt's chunk its rows), and where its indexer scores its rows in groups, a group's rows (`group_rows`)."""
        from verity_vllm.definitions.registry.sparse_mla_trtllm import ctas_kv
        sms = int(self.s.tp.num_sms)
        out = [int(launch), self.s.launch(len(requests)),
               ctas_kv(sum(r.rows for r in requests), sms=sms, max_seq_len=TOPK, top_k=TOPK),
               ctas_kv(len(requests), sms=sms, max_seq_len=TOPK, top_k=TOPK)]
        for r in requests:
            assert r.kept is not None or not r.drafts
            out += [r.start, r.rows, int(r.kept) if r.drafts and r.kept is not None else r.rows]
        if self.groups(requests) > 1:
            out.append(self.group_rows(requests[0]))
        return out

    def wiring(self, requests: Sequence[Request], launch: int) -> tuple[list, dict[str, list]]:
        """The wiring of a step of ``requests`` at ``launch``, ``[segment, args]`` items, and its segments by name."""
        shape = self.shape(requests, launch)
        if shape not in self._wirings:
            e = _Emit(self.s.world)
            _Step(self, e, shape).build()
            e.section()
            segments: dict[str, list] = {}
            items = []
            for units, args in e.sections:
                name = named(units)
                segments.setdefault(name, units)
                items.append([name, args])
            self._wirings[shape] = (items, segments)
        return self._wirings[shape]


class _Step:
    """The calls of a step of one shape, emitted in the fold's order."""

    def __init__(self, wires: ServedWires, e: _Emit, shape: Shape) -> None:
        s = self.s = wires.s
        self.f, self.e, self.shape = wires.f, e, shape
        self.q = len(shape.requests)
        self.M, self.Mq = Lin.of("p0"), Lin.of("p1")
        from verity_vllm.definitions.registry import tp_allreduce as AR
        self.fused_max = AR.fused_max_tokens(s.H, s.world, (s.tp.compute_capability, s.tp.num_sms))
        self.unfused = s.world > 1 and shape.launch > self.fused_max
        self.cos = self.f["cos_sin"][0]
        self.eq = {"M": shape.named[0], "Mq": shape.named[1], "q": shape.named[2], "n": True}
        self.runs: list[_Run] = []
        self.first: list[Lin] = []
        prefix = Lin()
        for r, (_, _, short, long, *_) in enumerate(shape.requests):
            start, rows = self.start(r), self.rows(r)
            self.first.append(prefix)
            cut = Lin(None, TOPK) - start
            if short:
                n = cut if long else rows
                self.runs.append(_Run(r, Lin(), prefix, n, False))
                prefix = prefix + n
            if long and shape.groups > 1:
                G = Lin.of(f"p{4 + 3 * self.q}")
                for g in range(shape.groups):
                    self.runs.append(_Run(r, G * g, prefix + G * g, G if g + 1 < shape.groups else rows - G * g, True))
                prefix = prefix + rows
            elif long:
                first = cut if short else Lin()
                self.runs.append(_Run(r, first, prefix, rows - first, True))
                prefix = prefix + rows - first
        self.R = prefix
        self.logits = sum(s.k + 1 if d else 1 for d, *_ in shape.requests)

    # the step's parameters (`ServedWires.params`)
    def start(self, r: int) -> Lin:
        return Lin.of(f"p{4 + 3 * r}")

    def rows(self, r: int) -> Lin:
        return Lin.of(f"p{5 + 3 * r}")

    def cont(self, r: int) -> Lin:
        """The index in its request of the row request r's later draft passes continue from."""
        return Lin.of(f"p{6 + 3 * r}") - 1

    def keys(self, row: _Row) -> Lin:
        return self.start(row.run.r) + row.j + 1

    def flag(self, r: int, name: str) -> bool:
        return self.shape.requests[r][("drafts", "hist", "short", "long", "one", "cont_long").index(name)]

    def row(self, r: int, j: Lin) -> _Row:
        """Row j of request r, in the run that holds it (j a row's index in its request, with its kind known)."""
        runs = [x for x in self.runs if x.r == r]
        if len(runs) == 1:
            return _Row(runs[0], j - runs[0].first)
        long = self.flag(r, "cont_long")
        kind = [x for x in runs if x.long == long]
        run = kind[0] if j == 0 else kind[-1]
        return _Row(run, j - run.first)

    def rope(self, pos: Lin) -> tuple:
        return ("wx", self.cos + pos * self.s.R, self.s.R)

    def w(self, path: str, more: int = 0) -> tuple:
        base, leaves = self.f[path]
        return ("w", base, leaves, (), more)

    def grid(self, base: int, N: int, K: int) -> tuple:
        """TRT-LLM's shuffled BlockMajorK expert stack [E, N, K] at ``base`` as the routed experts read it."""
        E = self.s.E
        return ("w", base, E * N * K, ("grid", 128, 1, ((K // 128, 128 * N), (2, 1024), (8, 128), (N // 16, 2048), (E, N * K))), 0)

    def ring(self, at: _At, n: int, merged: bool) -> tuple:
        return ("ring", _N(at, 0, n), n, merged)

    def tee(self, op: str, rows: str, real: bool = True) -> str:
        """``t=N/`` where the fold names a call with its row's position: its pattern attributes its rows (``real``: a row of
        the pass, not its launch's padding), or its row count (``rows``: the launch M, the later launch Mq, one a request q,
        the pass's n) is the step's rows' or its logits rows'."""
        return "t=N/" if (real and op.split("[")[0] in ATTRIBUTED) or self.eq[rows] else ""

    # calls over a pass's rows
    def wide(self, did: str, site: str, *ops: Sequence[Any], count: Lin | int) -> Place:
        return _wide(self.e.call(did, site, *ops, count=count))

    def padded(self, did: str, site: Callable[[bool], str], real: Lin | int, count: Lin | int,
               ops: Callable[[bool], Sequence[Sequence[Any]]]) -> Place:
        """``count`` calls, the first ``real`` the pass's rows and the rest its launch's padding rows, with their sites and
        operands (``site(pad)``, ``ops(pad)``, each read of a call of the pass's rows read at the call's row 0)."""
        at = self.e.call(did, site(False), *ops(False), count=real)
        pad = [[_N(x.at + real, x.base, x.count, x.shape) if isinstance(x, _N) else x for x in op] for op in ops(True)]
        self.e.call(did, site(True), *pad, count=Lin.of(count) - real)
        return _wide(at)

    def looped(self, runs: Sequence[_Run], body: Callable[[_Row], list[_At]], peel: bool = False) -> list[Place]:
        """The calls ``body`` states of a row, for each row of ``runs``, a loop a run (``peel``: the first run's first row
        stated apart, its calls after its first where the loop's would be): the place of each call ``body`` returns."""
        places: list[dict[_Run, Callable[[Lin], _At]]] = []

        def loop(run: _Run, shift: int) -> None:
            got: list[_At] = []

            def one() -> None:
                ats = body(_Row(run, Lin.of("i") + shift))
                if not self.e.measuring:
                    got[:] = ats
            self.e.each(run.count - shift, one)
            while len(places) < len(got):
                places.append({})
            for k, at in enumerate(got):
                places[k][run] = lambda i, at=at: _At(at.sec, at.pos.sub("i", i - shift))
        for n, run in enumerate(runs):
            if peel and n == 0:
                body(_Row(run, Lin()))
                loop(run, 1)
            else:
                loop(run, 0)
        return [_looped(p) for p in places]

    # Definitions
    def ids(self) -> None:
        from verity_vllm.definitions.registry import (
            b1,
            b1_tp2,
            dsa,
            dsa_ds_mla,
            dsa_e4m3,
            dsa_topk_mask,
            mtp_draft,
            spec,
            trtllm_moe_routed,
        )
        from verity_vllm.definitions.registry import cuda_rmsnorm as C
        from verity_vllm.definitions.registry import deepgemm as DG
        from verity_vllm.definitions.registry.boolean_rope import RoPEHeadGptJV2
        from verity_vllm.definitions.registry.dsa_norm import DsaRMSNorm
        from verity_vllm.definitions.registry.ragged_mha_trtllm import (
            RAGGED_MHA_TRTLLM_GLM53,
            RaggedMhaTrtllm,
        )
        from verity_vllm.definitions.registry.sparse_mla_trtllm import (
            SPARSE_MLA_E4M3_TRTLLM_GLM53,
            SparseMlaE4m3Trtllm,
        )
        s, b = self.s, self.s._bind
        H, W = s.H, s.KVL + s.R
        self.quant = {K: _pid(b(DG.Fp8GroupQuantUe8m0Byte, K=K)) for K in (H, s.QL, s.KVL, s.NH * s.VH, s.I, s.SI)}
        self.mm: Callable[[int, int], str] = lambda K, N: _pid(b(DG.ScaledMmMxf8Rows, K=K, N=N))
        self.shard = _pid(s.shard(), **({"START": f"{s.VS}*r"} if "START=" in s.shard().id else {}))
        if s.world > 1:
            ar = b1_tp2.all_reduce(s.world, H)
            self.all_reduce = _pid(Need(ar.name, ar.id))
            g = b1_tp2.all_gather(s.world, s.VS)
            self.gather = _pid(Need(g.name, g.id))
        self.rms = lambda M: _pid(s._rmsnorm(M))
        self.first_norm = lambda M: _pid(s._first_norm(M))
        self.arn = lambda M: _pid(s._all_reduce_norm(M))
        self.add_norm = lambda M: _pid(b(C.RMSNormFusedCudaVector8, N=H, EPS=s.EPS, BLOCK=C.launch_block(M, H, fused=True)))
        self.rope_head = _pid(b(RoPEHeadGptJV2, D=s.R))
        self.ragged = lambda T: _pid(b(RaggedMhaTrtllm, T=1, LSE=False, **RAGGED_MHA_TRTLLM_GLM53), T=T)
        self.cublas = lambda M, K, N: _pid(s._cublas(M, K, N))
        self.router = lambda M: _pid(s._router(M))
        self.dsa_rms = _pid(b(DsaRMSNorm, N=s.QL, EPS=s.EPS))
        self.latent = _pid(b(dsa_ds_mla.DsaLatentRowFp8, KVL=s.KVL, R=s.R, EPS=s.EPS))
        self.k_row = _pid(b(dsa.DsaIndexerKRow, D=s.ID, ROPE=s.R, EPS=INDEXER_K_EPS))
        self.mqa_q = _pid(b(dsa_e4m3.DsaMqaQCuteDsl, NH=s.NH, NOPE=s.KVL, R=s.R, SCALE=Q_SCALE))
        self.index_q = _pid(b(dsa_e4m3.DsaIndexerQCuteDsl, H=s.IH, D=s.ID, ROPE=s.R))
        self.uk = _pid(s._kind("batched_gemm", B=s.NH, K=s.NOPE, N=s.KVL, DOT=s.dot))
        self.uv = _pid(s._kind("batched_gemm", B=s.NH, K=s.KVL, N=s.VH, DOT=s.dot))
        long_ = TOPK + 1
        self.logits_of = lambda T: _pid(b(dsa.DsaMqaLogitsBlackwell, N=long_, H=s.IH, D=s.ID), N=T)
        self.topk = lambda T: _pid(b(dsa_topk_mask.DsaTopKRow, N=long_, TOPK=TOPK), N=T)
        self.short = _pid(b(dsa.DsaTopKShortRow, TOPK=TOPK))
        self.mask = lambda N: _pid(b(dsa_topk_mask.DsaTopKMask, N=2 * TOPK, TOPK=TOPK), N=N)
        self.settings = lambda N: _pid(b(dsa_topk_mask.DsaButterflySettings, N=2 * TOPK, K=TOPK), N=N)
        self.rows_pad = lambda T, N: _pid(b(dsa_topk_mask.DsaButterflyRowsPad, T=long_, N=2 * TOPK, K=TOPK, W=W, E=CACHE_BITS), T=T, N=N)
        self.rows_full = lambda N: _pid(b(dsa_topk_mask.DsaButterflyRows, N=2 * TOPK, K=TOPK, W=W, E=CACHE_BITS), N=N)
        self.sparse = lambda T, NS: _pid(b(SparseMlaE4m3Trtllm, T=TOPK, NS=1, **SPARSE_MLA_E4M3_TRTLLM_GLM53), T=T, NS=NS)
        self.silu = {width: _pid(s._kind("silu_mul", I=width)) for width in (s.I, s.SI)}
        self.routed_quant = _pid(b(DG.Fp8GroupQuantUe8m0, K=H, G=128))
        self.moe = _pid(b(trtllm_moe_routed.MoeFfnTrtllm, E=s.E, TOPK=s.TOPK_E, SCALE=s.RSF, H=H, I=s.SI))
        self.res_add = _pid(b(b1.ResidualAdd, N=H))
        self.select = _pid(b(b1.TokenSelect, V=s.V))
        self.accept = _pid(b(spec.Accept, K=s.k))
        block = 1 << (H - 1).bit_length()
        self.eh_norm = _pid(b(mtp_draft.MtpEhNorm, H=H, BLOCK=block, WARPS=EH_NORM_WARPS, EPS=s.EPS))
        self.eh_site = f"t=N/layers.{s.NL}/eh_norm" if s.world > 1 else "t=N/eh_norm"
        self.pad32 = const(32, 0xFFFFFFFF).id
        self.pad8 = const(8, 0).id
        self.len32 = lambda e: const(32, 0).id.replace("0" * 8, f"$h8({e.text()})")
        self.pos = lambda e: const(64, 0).id.replace("0" * 16, f"$h16({e.text()})")

    @staticmethod
    def cls(T: Lin) -> str:
        """The class of a row of T keys past TOPK: T rounded up to a multiple of TOPK."""
        return f"-(-({T.text()})//{TOPK})*{TOPK}"

    def build(self) -> None:
        s, e, shape, M, R = self.s, self.e, self.shape, self.M, self.R
        self.ids()
        H = s.H
        e.section()
        first: _At | None = None
        for r in range(self.q):
            at = e.call(self.shard, f"{self.tee('embed_tokens', 'M')}embed_tokens",
                        [H_] if self.flag(r, "drafts") else [["p", "prompt_N", 1, []]], [self.w("embed")], count=self.rows(r))
            first = first or at
        assert first is not None
        e.call(self.shard, "embed_tokens", [H_], [self.w("embed")], count=M - R)
        ar = self.reduce(_wide(first), H, lambda r: "t=N/all_reduce", self.rows, lambda r: self.flag(r, "one"))
        out, resid, sel = ar, (ar, 0, s.world == 1), None
        indexers = sorted(s.indexer_layers)
        for L in range(s.NL):
            e.section()
            path = f"dense_layers.{L}" if s.dense > L else f"layers.{L - s.dense}"
            ix = f"indexers.{indexers.index(L)}" if L in s.indexer_layers else None

            def site(op: str, rows: str = "M", real: bool = True, L: int = L) -> str:
                return f"{self.tee(op, rows, real)}layers.$({e.arg('layer', L)})/{op}"

            def wf(name: str, path: str = path) -> tuple:
                return self.w(f"{path}.{name}")

            def iwf(name: str, ix: str | None = ix) -> tuple:
                return self.w(f"{ix}.{name}")
            if L == 0 and s.world == 1:
                x = self.wide(self.first_norm(shape.launch), f"{self.tee('input_layernorm', 'M')}input_layernorm",
                              [_N(ar(self.row0()), 0, H)], [wf("ln1")], count=M)
                real: Lin = M
            elif L == 0:
                x = self.padded(self.rms(shape.launch), lambda pad: site("input_layernorm"), R, M,
                                lambda pad: [[H_] if pad else [_N(ar(self.row0()), 0, H)], [wf("ln1")]])
                real = M
            else:
                x = self.reduce_norm(out, resid, wf("ln1"), site, "input_layernorm")
                real = M if self.unfused or s.world == 1 else R
                resid = (x, H, True)
            got = self.attention(x, real, site, wf, iwf if ix else None, sel)
            sel = got["sel"]
            post = self.reduce_norm(got["o"], resid, wf("ln2"), site, "post_attention_layernorm")
            out = self.moe_ffn(post, R, M, shape.launch, site, wf) if s.dense <= L else self.mlp(post, site, wf)
            resid = (post, H, True)
        e.section()
        fin = self.reduce_norm(out, resid, self.w("norm"), lambda op, rows="M", real=True: f"{self.tee(op, rows, real)}{op}", "norm")
        lm = []
        for r in range(self.q):
            last = self.first[r] + (0 if self.flag(r, "drafts") else self.rows(r) - 1)
            lm.append(e.call(self.cublas(self.logits, H, s.VS), "t=N/lm_head", [_N(fin(self.row0()) + last, 0, H)],
                             [self.w("lm_head")], count=s.k + 1 if self.flag(r, "drafts") else 1))
        ag = [e.call(self.gather, "t=N/all_gather", [self.ring(lm[r], s.VS, not self.flag(r, "drafts"))],
                     count=s.k + 1 if self.flag(r, "drafts") else 1) if s.world > 1 else lm[r] for r in range(self.q)]
        bonus = [e.call(self.select, "t=N/argmax", [_N(ag[r] + (s.k if self.flag(r, "drafts") else 0), 0, s.V)]) for r in range(self.q)]
        drafts = {r: e.call(self.select, "t=N/argmax", [_N(ag[r], 0, s.V)], count=s.k) for r in range(self.q) if self.flag(r, "drafts")}
        for r, at in drafts.items():
            e.call(self.accept, "t=N/accept", [H_], [*(_N(at + j, 0, 1) for j in range(s.k)), _N(bonus[r], 0, 1)])
        prev = self.first_draft(fin)
        for p in range(2, s.k + 1):
            prev = self.later_draft(p, prev)

    def row0(self) -> _Row:
        """The pass's first row, from which a call of the pass's rows a row reads its row's input."""
        return _Row(self.runs[0], Lin())

    def reduce(self, src: Place, n: int, site: Callable[[int], str], rows: Callable[[int], Lin | int],
               one: Callable[[int], bool], first: Callable[[int], Lin] | None = None) -> Place:
        """The all-reduce of each row of ``src`` (``rows(r)`` a request, from row ``first(r)`` of the pass), a request's peers'
        parts one where it has one row; at one rank ``src`` itself."""
        if self.s.world == 1:
            return src
        start = None
        for r in range(self.q):
            g = self.first[r] if first is None else first(r)
            at = self.e.call(self.all_reduce, site(r), [self.ring(src(self.row0()) + g, n, one(r))], count=rows(r))
            start = start or at
        assert start is not None
        return _wide(start)

    def reduce_norm(self, src: Place, resid: tuple[Place, int, bool], weight: tuple, site: Callable[..., str], name: str,
                    later: bool = False) -> Place:
        """The residual norm ``name`` of each row of the pass (``later``: one a request) over the all-reduce of ``src`` and
        the residual ``resid`` (its place, first leaf, and whether it has its launch's padding rows): fused where the launch
        is at most the fused call's, else the all-reduce of the pass's rows and the add and norm of the launch's."""
        H, z = self.s.H, self.row0()
        launch = self.shape.later if later else self.shape.launch
        if self.s.world == 1:
            place, base, _ = resid
            return self.wide(self.add_norm(launch), site(name, "Mq" if later else "M"), [_N(src(z), 0, H)], [_N(place(z), base, H)],
                             [weight], count=self.Mq if later else self.M)
        if not later and self.unfused:
            ar = self.reduce(src, H, lambda r: site("all_reduce", "n"), self.rows, lambda r: self.flag(r, "one"))
            place, base, full = resid
            return self.padded(self.add_norm(launch), lambda pad: site(name, "M"), self.R, self.M,
                               lambda pad: [[H_] if pad else [_N(ar(z), 0, H)], [H_] if pad and not full else [_N(place(z), base, H)],
                                            [weight]])
        start = None
        for r in range(self.q):
            g = Lin(None, r) if later else self.first[r]
            at = self.e.call(self.arn(launch), site("fused_allreduce_rms_norm", "n"),
                             [self.ring(src(z) + g, H, later or self.flag(r, "one"))], [_N(resid[0](z) + g, resid[1], H)], [weight],
                             count=1 if later else self.rows(r))
            start = start or at
        assert start is not None
        return _wide(start)

    def attention(self, x: Place, real: Lin, site: Callable[..., str], wf: Callable[[str], Any], iwf: Callable[[str], Any] | None,
                  sel: Any, draft: bool = False) -> dict[str, Any]:
        """A layer's attention over a pass at the step's launch (the target's, the first draft pass's), its first ``real``
        rows of ``x`` the pass's calls', each row selecting its keys (``iwf``: its indexer's weights) or reading the
        selection ``sel`` its indexer layer made; in a dense prefill the target's layers select none and every row attends
        to all its keys (`dense_rows`)."""
        s, e, M, R, launch = self.s, self.e, self.M, self.R, self.shape.launch
        H, QL, KVL, RD, NOPE, NH, IH, ID = s.H, s.QL, s.KVL, s.R, s.NOPE, s.NH, s.IH, s.ID
        W = KVL + RD
        runs, z = self.runs, self.row0()
        q8 = self.padded(self.quant[H], lambda pad: site("fp8_quant"), real, M, lambda pad: [[H_] if pad else [_N(x(z), 0, H)]])
        qkv = self.wide(self.mm(H, QL + W), site("fused_qkv_a_proj"), [_N(q8(z), 0, H)], [_N(q8(z), H, H // 128)],
                        [wf("qkv_a_w")], [wf("qkv_a_ws")], count=M)
        if iwf:
            wk = self.padded(self.cublas(launch, H, ID + IH), lambda pad: site("wk_weights_proj"), real, M,
                             lambda pad: [[H_] if pad else [_N(x(z), 0, H)], [iwf("wk_w")]])
        qa = self.wide(self.dsa_rms, site("q_a_layernorm", "n"), [_N(qkv(z), 0, QL)], [wf("q_a_ln")], count=R)
        lat = self.looped(runs, lambda row: [e.call(self.latent, site("kv_a_layernorm", "n"), [_N(qkv(row), QL, W)], [wf("kv_a_ln")],
                                                    [self.rope(self.keys(row) - 1)], [wf("k_scale")])])[0]
        if iwf:
            ik = self.looped(runs, lambda row: [e.call(self.k_row, site("indexer_k", "n"), [_N(wk(row), 0, ID)], [iwf("k_norm_w")],
                                                       [iwf("k_norm_b")], [self.rope(self.keys(row) - 1)])])[0]
        qq = self.padded(self.quant[QL], lambda pad: site("fp8_quant"), R, M, lambda pad: [[H_] if pad else [_N(qa(z), 0, QL)]])
        qb = self.wide(self.mm(QL, NH * (NOPE + RD)), site("q_b_proj"), [_N(qq(z), 0, QL)], [_N(qq(z), QL, QL // 128)],
                       [wf("q_b_w")], [wf("q_b_ws")], count=M)
        uk = self.wide(self.uk, site("W_UK_T"), [_N(qb(z), 0, NH * NOPE, (NOPE, NOPE + RD, 1))],
                       self.heads_of(wf, "w_uk_t", NOPE, KVL), count=M)
        if iwf:
            iq8 = self.padded(self.quant[QL], lambda pad: site("fp8_quant"), R, M, lambda pad: [[H_] if pad else [_N(qa(z), 0, QL)]])
            iqb = self.wide(self.mm(QL, IH * ID), site("wq_b"), [_N(iq8(z), 0, QL)], [_N(iq8(z), QL, QL // 128)],
                            [iwf("wq_b_w")], [iwf("wq_b_ws")], count=M)
        mq = self.looped(runs, lambda row: [e.call(self.mqa_q, site("mqa_q", "n"), [_N(uk(row), 0, NH * KVL)],
                                                   [_N(qb(row), NOPE, NH * RD, (RD, NOPE + RD, 1))], [self.rope(self.keys(row) - 1)])])[0]
        if iwf:
            iq = self.looped(runs, lambda row: [e.call(self.index_q, site("indexer_q", "n"), [_N(iqb(row), 0, IH * ID)],
                                                       [self.rope(self.keys(row) - 1)], [_N(wk(row), ID, IH)])])[0]

            def logits(row: _Row) -> list[_At]:
                hist = [H_] if self.flag(row.run.r, "hist") else []
                head = ik(_Row(row.run, row.i - row.j))
                T = self.keys(row)
                return [e.call(self.logits_of(T), site("mqa[t=N]", "n"), [_N(iq(row), 0, IH * ID)], [_N(iq(row), IH * ID, IH)],
                               [*hist, _Rows(head, row.j + 1, 0, ID)], [*hist, _Rows(head, row.j + 1, ID, 1)])]
            if draft or not self.shape.dense:
                chosen: dict[_Run, Place] = {}
                for group in [[x] for x in runs] if self.shape.groups > 1 else [runs]:
                    chosen.update(self.select_keys(self.looped(group, logits)[0], site, group))
                sel = _by_run(chosen)
        if self.shape.dense:
            o = self.out_proj(self.dense_rows(qb, lat, site, wf, draft), runs, R, M, site, wf, absorbed=False)
        else:
            o = self.out_proj(self.sparse_rows(mq, lat, sel, site), runs, R, M, site, wf)
        return {"o": o, "sel": sel, "lat": lat}

    def dense_rows(self, qb: Place, lat: Place, site: Callable[..., str], wf: Callable[[str], Any], draft: bool) -> Place:
        """A dense prefill's attention: each row's rotated query heads, the prompt's keys and values (kv_b_proj of its latent
        rows), and each row's ragged MHA over its rows so far, oldest first."""
        s, e, z = self.s, self.e, self.row0()
        KVL, RD, NOPE, NH, VH = s.KVL, s.R, s.NOPE, s.NH, s.VH
        pe = [self.looped(self.runs, lambda row, h=h: [
            e.call(self.rope_head, f"t=N/layers.0/q_pe[h={h}]" if draft else site(f"q_pe[h={h}]", "n"),
                   [_N(qb(row), h * (NOPE + RD) + NOPE, RD)], [self.rope(self.keys(row) - 1)])])[0] for h in range(NH)]
        kq = self.wide(self.quant[KVL], site("fp8_quant", "n"), [_N(lat(z), 0, KVL)], count=self.R)
        kv = self.wide(self.mm(KVL, NH * (NOPE + VH)), site("kv_b_proj", "n"), [_N(kq(z), 0, KVL)], [_N(kq(z), KVL, KVL // 128)],
                       [wf("kv_b_w")], [wf("kv_b_ws")], count=self.R)

        def one(row: _Row) -> list[_At]:
            key = self.row(row.run.r, Lin.of("j"))
            q = [x for h in range(NH) for x in (_N(qb(row), h * (NOPE + RD), NOPE), _N(pe[h](row), 0, RD))]
            k = [x for h in range(NH) for x in (_N(kv(key), h * (NOPE + VH), NOPE), _N(lat(key), KVL, RD))]
            v = [_N(kv(key), NOPE, NH * VH, (VH, NOPE + VH, 1))]
            T = self.keys(row)
            return [e.call(self.ragged(T), site(f"dense_mha[T=$({T.text()})]", "n"), q, [_Rep(row.j + 1, k)], [_Rep(row.j + 1, v)])]
        return self.looped(self.runs, one)[0]

    def select_keys(self, lg: Place, site: Callable[..., str], runs: Sequence[_Run]) -> dict[_Run, Place]:
        """Each row of ``runs`` (rows the indexer scores at once)' top-k of its logits: a row of at most TOPK keys its length's
        shortcut, a row past it its mask over its class (its keys past its own the pad, stated at the first such row) and
        the concentrator's settings for it; the settings' place by run."""
        e = self.e
        pad: list[_At] = []

        def long_(row: _Row) -> list[_At]:
            T = self.keys(row)
            N = self.cls(T)
            e.call(self.topk(T), site("topk[t=N]", "n"), [_N(lg(row), 0, T)])
            if not pad:
                pad.append(e.call(self.pad32, "t=N/topk_mask[t=N]/pad"))
            mk = e.call(self.mask(N), site("topk_mask[t=N]", "n"), [_N(lg(row), 0, T), _N(pad[0], 0, f"{N}-({T.text()})", (1, 0, 0))])
            return [e.call(self.settings(N), site("topk_settings[t=N]", "n"), [_N(mk, 0, N)])]

        def short(row: _Row) -> list[_At]:
            n = e.call(self.len32(self.keys(row)), "t=N/topk[t=N]/len")
            e.call(self.short, site("topk[t=N]", "n"), [_N(n, 0, 1)])
            return []
        places: dict[_Run, Place] = {}
        for run in runs:
            if run.long:
                places[run] = self.looped([run], long_, peel=not pad)[0]
            else:
                self.looped([run], short)
        return places

    def sparse_rows(self, mq: Place, lat: Place, sel: Any, site: Callable[..., str]) -> Place:
        """Each row's sparse MLA over its keys: a row of at most TOPK keys over its rows of the cache, a row past it over the
        TOPK rows the concentrator routes from its class at the settings ``sel`` (padded past its keys)."""
        e, s = self.e, self.s
        KVL, RD, NH = s.KVL, s.R, s.NH
        W = KVL + RD
        NS = Lin.of("p2")
        pad: list[_At] = []

        def one(row: _Row) -> list[_At]:
            T = self.keys(row)
            hist = [H_] if self.flag(row.run.r, "hist") else []
            mine = _Rows(lat(_Row(row.run, row.i - row.j)), row.j + 1, W, W)
            if row.run.long:
                rp = self.concentrate(T, sel(row), [*hist, mine], pad[0], lambda: site("sparse_mla_rows[t=N]", "n"))
                read: list[Any] = [_N(rp, 0, TOPK * W)]
                Tn: Lin | int = TOPK
            else:
                read, Tn = [*hist, mine], T
            return [e.call(self.sparse(Tn, NS), site(f"sparse_mla[t=N,ctas=$({NS.text()})]", "n"),
                           [_N(mq(row), 0, NH * KVL, (KVL, W, 1))], [_N(mq(row), KVL, NH * RD, (RD, W, 1))], read)]
        places: dict[_Run, Place] = {}
        for run in self.runs:
            if run.long and not pad:
                pad.append(e.call(self.pad8, "t=N/sparse_mla_rows[t=N]/pad"))
            places[run] = self.looped([run], one)[0]
        return _by_run(places)

    def concentrate(self, T: Lin, settings: _At, rows: list, pad: _At, site: Callable[[], str]) -> _At:
        """The TOPK rows the concentrator routes at ``settings`` from a row of T keys' class: its ``rows`` padded to the class
        with ``pad``'s, or unpadded where T fills it."""
        e, W = self.e, self.s.KVL + self.s.R
        N = self.cls(T)
        sw = _N(settings, 0, f"sw({N},{TOPK})")
        at = _At(e.sec, e.n)
        e.cond(f"({T.text()})%{TOPK}",
               lambda: e.call(self.rows_pad(T, N), site(), [sw], rows, [_N(pad, 0, f"({N}-({T.text()}))*{W}", (1, 0, 0))]),
               lambda: e.call(self.rows_full(N), site(), [sw], rows))
        return at

    def heads_of(self, wf: Callable[[str], Any], name: str, K: int, N: int) -> list:
        w = wf(name)
        return [("w", w[1], K * N, (K, 1, N), h * K * N) for h in range(self.s.NH)]

    def out_proj(self, sp: Place, runs: Sequence[_Run], n: Lin | int, M: Lin, site: Callable[..., str],
                 wf: Callable[[str], Any], uv_rows: str = "n", absorbed: bool = True) -> Place:
        """The values of a pass's n rows (``absorbed``: the attention's latent output through W_UV), and o_proj at its launch
        M (its padding rows' quant reads carried values)."""
        s, e = self.s, self.e
        HV = s.NH * s.VH
        uv = self.looped(runs, lambda row: [e.call(self.uv, site("W_UV", uv_rows), [_N(sp(row), 0, s.NH * s.KVL)],
                                                   self.heads_of(wf, "w_uv", s.KVL, s.VH))])[0] if absorbed else sp
        z = _Row(runs[0], Lin())
        oq = self.padded(self.quant[HV], lambda pad: site("fp8_quant", "Mq" if M is self.Mq else "M"), n, M,
                         lambda pad: [[H_] if pad else [_N(uv(z), 0, HV)]])
        return self.wide(self.mm(HV, s.H), site("o_proj", "Mq" if M is self.Mq else "M"), [_N(oq(z), 0, HV)], [_N(oq(z), HV, HV // 128)],
                         [wf("o_w")], [wf("o_ws")], count=M)

    def mlp(self, post: Place, site: Callable[..., str], wf: Callable[[str], Any]) -> Place:
        s, H, mid, M, z = self.s, self.s.H, self.s.I, self.M, self.row0()
        q8 = self.padded(self.quant[H], lambda pad: site("fp8_quant"), self.R, M,
                         lambda pad: [[H_] if pad and not (self.unfused or s.world == 1) else [_N(post(z), 0, H)]])
        gu = self.wide(self.mm(H, 2 * mid), site("gate_up_proj"), [_N(q8(z), 0, H)], [_N(q8(z), H, H // 128)], [wf("gate_up_w")],
                       [wf("gate_up_ws")], count=M)
        si = self.wide(self.silu[mid], site("silu_and_mul"), [_N(gu(z), 0, 2 * mid)], count=M)
        sq = self.wide(self.quant[mid], site("fp8_quant"), [_N(si(z), 0, mid)], count=M)
        return self.wide(self.mm(mid, s.H), site("down_proj"), [_N(sq(z), 0, mid)], [_N(sq(z), mid, mid // 128)], [wf("down_w")],
                         [wf("down_ws")], count=M)

    def moe_ffn(self, post: Place, n: Lin | int, M: Lin, launch: int, site: Callable[..., str], wf: Callable[[str], Any]) -> Place:
        """The shared and routed experts of a pass's n rows at its launch M (``launch`` its value): the calls of the launch
        whose input is a call of the pass's rows read carried values in its padding rows (a launch past the fused norm's
        normalizes its padding rows too, as one rank does every launch's); a launch past `SHARED_STREAM_ROWS` routes its rows
        before its shared experts."""
        H, SI, E, z = self.s.H, self.s.SI, self.s.E, self.row0()
        rows = "Mq" if M is self.Mq else "M"
        full = self.s.world == 1 or self.unfused and M is not self.Mq

        def first(pad: bool) -> list:
            return [H_] if pad and not full else [_N(post(z), 0, H)]

        def gate() -> Place:
            return self.padded(self.router(launch), lambda pad: site("gate", rows, not pad), n, M, lambda pad: [first(pad), [wf("gate_w")]])
        g = gate() if launch > SHARED_STREAM_ROWS else None
        pq = self.padded(self.quant[H], lambda pad: site("per_token_group_fp8_quant_packed", rows), n, M, lambda pad: [first(pad)])
        sgu = self.wide(self.mm(H, 2 * SI), site("fp8_gemm_nt_op", rows), [_N(pq(z), 0, H)], [_N(pq(z), H, H // 128)],
                        [wf("sh_gate_up_w")], [wf("sh_gate_up_ws")], count=M)
        si = self.wide(self.silu[SI], site("silu_and_mul", rows), [_N(sgu(z), 0, 2 * SI)], count=M)
        sq = self.wide(self.quant[SI], site("per_token_group_fp8_quant_packed", rows), [_N(si(z), 0, SI)], count=M)
        sd = self.wide(self.mm(SI, H), site("fp8_gemm_nt_op", rows), [_N(sq(z), 0, SI)], [_N(sq(z), SI, SI // 128)],
                       [wf("sh_down_w")], [wf("sh_down_ws")], count=M)
        g = g or gate()
        rq = self.padded(self.routed_quant, lambda pad: site("routed_input_quant", rows), n, M, lambda pad: [first(pad)])
        experts = [wf("w13_ws"), wf("w2_ws")]
        w13, w2 = self.grid(wf("w13")[1], 2 * SI, H), self.grid(wf("w2")[1], H, SI)
        mo = self.padded(self.moe, lambda pad: site("routed", rows, not pad), n, M,
                         lambda pad: [[_N(g(z), 0, E)], [wf("gate_bias")], [_N(rq(z), 0, H)], [_N(rq(z), H, H // 128)], [w13],
                                      [experts[0]], [w2], [experts[1]]])
        return self.wide(self.res_add, site("residual", rows), [_N(sd(z), 0, H)], [_N(mo(z), 0, H)], count=M)

    # the draft layer
    def draft_site(self, op: str, rows: str, real: bool = True) -> str:
        return f"{self.tee(op, rows, real)}{f'layers.{self.s.NL}/' if op in DRAFT_LAYERED else ''}{op}"

    def first_draft(self, fin: Place) -> dict[str, Any]:
        """The draft layer's first pass over the target's rows at its launch, with its own indexer, and the one token a
        request it drafts from the row its later passes continue from."""
        e, H, z = self.e, self.s.H, self.row0()
        e.section()
        start = None
        for r in range(self.q):
            at = e.call(self.shard, "t=N/embed_tokens", [H_], [self.w("embed")], count=self.rows(r))
            start = start or at
        assert start is not None
        ar = self.reduce(_wide(start), H, lambda r: "t=N/all_reduce", self.rows, lambda r: self.flag(r, "one"))
        c = self.looped(self.runs, lambda row: [e.call(self.pos(self.keys(row) - 1), "t=N/eh_norm/pos")])[0]
        eh = self.wide(self.eh_norm, self.eh_site, [_N(c(z), 0, 1)], [_N(ar(z), 0, H)], [_N(fin(z), 0, H)],
                       [self.w("draft.enorm")], [self.w("draft.hnorm")], count=self.R)
        return self.draft_layer(eh, None)

    def draft_layer(self, eh: Place, prev: dict[str, Any] | None, p: int = 1) -> dict[str, Any]:
        """Draft pass ``p``'s decoder layer and head after its eh-norms ``eh``: the first pass (``prev`` None) over the
        target's rows at its launch, selecting each row's keys; a later one over a row a request at the later launch, reading
        the first pass's selection and rows (``prev``)."""
        s, e, H, z = self.s, self.e, self.s.H, self.row0()
        later = prev is not None
        M, n, launch = (self.Mq, Lin(None, self.q), self.shape.later) if later else (self.M, self.R, self.shape.launch)
        rows = "Mq" if later else "M"

        def site(op: str, kind: str = rows, real: bool = True) -> str:
            if kind == "n" and later:
                kind = "q"
            return self.draft_site(op, kind, real)

        def wf(name: str) -> tuple:
            return self.w(f"draft.layer.{name}")

        def iwf(name: str) -> tuple:
            return self.w(f"draft.indexer.{name}")
        ep = self.padded(self.cublas(launch, 2 * H, H), lambda pad: site("eh_proj"), n, M,
                         lambda pad: [[H_] if pad else [_N(eh(z), 0, 2 * H)], [self.w("draft.eh_proj")]])
        x = self.wide(self.rms(launch), site("input_layernorm"), [_N(ep(z), 0, H)], [wf("ln1")], count=M)
        if later:
            o = self.later_attention(x, site, wf, prev, p)
            got: dict[str, Any] = {}
        else:
            got = self.attention(x, M, site, wf, iwf, None, draft=True)
            o = got["o"]
        post = self.reduce_norm(o, (ep, 0, True), wf("ln2"), site, "post_attention_layernorm", later)
        out = self.moe_ffn(post, n, M, launch, site, wf)
        fin = self.reduce_norm(out, (post, H, True), self.w("draft.shared_head_norm"), site, "norm", later)
        lm = []
        for r in range(self.q):
            row = Lin(None, r) if later else self.first[r] + self.cont(r)
            lm.append(e.call(self.cublas(self.q, H, s.VS), "t=N/lm_head" if later else f"{self.tee('lm_head', 'q')}lm_head",
                             [_N(fin(z) + row, 0, H)], [self.w("lm_head")]))
        ag = [e.call(self.gather, "t=N/all_gather", [self.ring(lm[r], s.VS, True)]) if s.world > 1 else lm[r] for r in range(self.q)]
        pick = "t=N/argmax" if later else f"{self.tee('argmax', 'q')}argmax"
        sel = [e.call(self.select, pick, [_N(ag[r], 0, s.V)]) for r in range(self.q)]
        if later:
            assert prev is not None
            return {"fin": fin, "sel": sel, "settings": prev["settings"], "lat": prev["lat"], "first": False}
        return {"fin": fin, "sel": sel, "settings": got["sel"], "lat": got["lat"], "first": True}

    def later_draft(self, p: int, prev: dict[str, Any]) -> dict[str, Any]:
        """Draft pass p (2 to k) over one row a request at the later launch, continuing from the row its later passes continue
        from and reading the selection the first pass made for that row."""
        e, H, z = self.e, self.s.H, self.row0()
        e.section()
        emb = self.wide(self.shard, "t=N/embed_tokens", [_N(prev["sel"][0], 0, 1)], [self.w("embed")], count=self.q)
        ar = self.reduce(emb, H, lambda r: "t=N/all_reduce", lambda r: 1, lambda r: True, lambda r: Lin(None, r))
        c = [e.call(self.pos(self.start(r) + self.cont(r) + p - 1), "t=N/eh_norm/pos") for r in range(self.q)]
        eh = []
        for r in range(self.q):
            hidden = _N(prev["fin"](z) + self.first[r] + self.cont(r), 0, H) if prev["first"] else _N(prev["fin"](z) + r, 0, H)
            eh.append(e.call(self.eh_norm, self.eh_site, [_N(c[r], 0, 1)], [_N(ar(z) + r, 0, H)], [hidden],
                             [self.w("draft.enorm")], [self.w("draft.hnorm")]))
        return self.draft_layer(_wide(eh[0]), prev, p)

    def later_attention(self, x: Place, site: Callable[..., str], wf: Callable[[str], Any], prev: dict[str, Any], p: int) -> Place:
        """A later draft pass's attention over its one row a request at the later launch, each reading the first pass's
        selection and latent rows for the row its request continues from."""
        s, e, q, Mq, z = self.s, self.e, self.q, self.Mq, self.row0()
        H, QL, KVL, RD, NOPE, NH = s.H, s.QL, s.KVL, s.R, s.NOPE, s.NH
        W = KVL + RD
        q8 = self.wide(self.quant[H], site("fp8_quant"), [_N(x(z), 0, H)], count=Mq)
        qkv = self.wide(self.mm(H, QL + W), site("fused_qkv_a_proj"), [_N(q8(z), 0, H)], [_N(q8(z), H, H // 128)], [wf("qkv_a_w")],
                        [wf("qkv_a_ws")], count=Mq)
        qa = self.wide(self.dsa_rms, site("q_a_layernorm", "q"), [_N(qkv(z), 0, QL)], [wf("q_a_ln")], count=q)
        pos = [self.start(r) + self.cont(r) + p - 1 for r in range(q)]
        for r in range(q):
            e.call(self.latent, site("kv_a_layernorm", "q"), [_N(qkv(z) + r, QL, W)], [wf("kv_a_ln")], [self.rope(pos[r])], [wf("k_scale")])
        qq = self.padded(self.quant[QL], lambda pad: site("fp8_quant"), q, Mq, lambda pad: [[H_] if pad else [_N(qa(z), 0, QL)]])
        qb = self.wide(self.mm(QL, NH * (NOPE + RD)), site("q_b_proj"), [_N(qq(z), 0, QL)], [_N(qq(z), QL, QL // 128)], [wf("q_b_w")],
                       [wf("q_b_ws")], count=Mq)
        uk = self.wide(self.uk, site("W_UK_T"), [_N(qb(z), 0, NH * NOPE, (NOPE, NOPE + RD, 1))], self.heads_of(wf, "w_uk_t", NOPE, KVL),
                       count=Mq)
        mq = [e.call(self.mqa_q, site("mqa_q", "q"), [_N(uk(z) + r, 0, NH * KVL)], [_N(qb(z) + r, NOPE, NH * RD, (RD, NOPE + RD, 1))],
                     [self.rope(pos[r])]) for r in range(q)]
        NS = Lin.of("p3")
        pad: list[_At] = []
        sp = []
        for r in range(q):
            T = self.start(r) + self.cont(r) + 1
            hist = [H_] if self.flag(r, "hist") else []
            mine = _Rows(prev["lat"](self.row(r, Lin())), self.cont(r) + 1, W, W)
            if self.flag(r, "cont_long"):
                if not pad:
                    pad.append(e.call(self.pad8, "t=N/sparse_mla_rows[t=N]/pad"))
                rp = self.concentrate(T, prev["settings"](self.row(r, self.cont(r))), [*hist, mine], pad[0],
                                      lambda: site("sparse_mla_rows[t=N]", "q"))
                read: list[Any] = [_N(rp, 0, TOPK * W)]
                Tn: Lin | int = TOPK
            else:
                read, Tn = [*hist, mine], T
            sp.append(e.call(self.sparse(Tn, NS), site(f"sparse_mla[t=N,ctas=$({NS.text()})]", "q"),
                             [_N(mq[r], 0, NH * KVL, (KVL, W, 1))], [_N(mq[r], KVL, NH * RD, (RD, W, 1))], read))
        return self.later_out(sp, site, wf)

    def later_out(self, sp: list[_At], site: Callable[..., str], wf: Callable[[str], Any]) -> Place:
        s, e, q, Mq = self.s, self.e, self.q, self.Mq
        HV = s.NH * s.VH
        uv = [e.call(self.uv, site("W_UV", "q"), [_N(sp[r], 0, s.NH * s.KVL)], self.heads_of(wf, "w_uv", s.KVL, s.VH)) for r in range(q)]
        oq = self.padded(self.quant[HV], lambda pad: site("fp8_quant"), q, Mq, lambda pad: [[H_] if pad else [_N(uv[0], 0, HV)]])
        z = self.row0()
        return self.wide(self.mm(HV, s.H), site("o_proj"), [_N(oq(z), 0, HV)], [_N(oq(z), HV, HV // 128)], [wf("o_w")], [wf("o_ws")],
                         count=Mq)
