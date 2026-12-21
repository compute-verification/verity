"""The advice: what the served engine chose, one record a line in one canonical JSON spelling, with no clock reading."""

from __future__ import annotations

import dataclasses
import enum
import json
import types
import typing
from collections.abc import Callable, Collection, Hashable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal, cast, get_args, get_origin

from .configuration import Configuration, Drafting, KvFormat, Mode, Setting
from .errors import Refused


class Sampling(enum.Enum):
    GREEDY = "greedy"
    RANDOM = "random"


@dataclass(frozen=True, kw_only=True)
class Device:
    """One rank's GPU as the driver reports it: ``capability`` is (major, minor)."""

    name: str
    capability: tuple[int, int]
    sms: int


@dataclass(frozen=True, kw_only=True)
class Header:
    """What served, read from vLLM, the devices and the process, never asked of an operator: the first record.
    ``vllm`` is the full commit of the build, ``devices`` one a rank, ``pins`` the engine pins armed."""

    configuration: str
    vllm: str
    libraries: Mapping[str, str]
    devices: tuple[Device, ...]
    mode: Mode
    kv_cache_dtype: KvFormat
    drafting: Drafting | None
    capture_sizes: tuple[int, ...]
    engine: Mapping[str, Setting]
    environment: Mapping[str, str]
    pins: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Arrive:
    """Request ``request`` joins before step ``before_step`` with a prompt of ``prompt_tokens``; one that samples
    carries its ``seed``, and is refused ``sampling-unseeded`` without one."""

    request: int
    before_step: int
    prompt_tokens: int
    sampling: Sampling
    seed: int | None
    salted: bool = False

    def __post_init__(self) -> None:
        if self.sampling is Sampling.RANDOM and self.seed is None:
            raise Refused("sampling-unseeded", f"request {self.request}")


@dataclass(frozen=True, kw_only=True)
class Span:
    """The ``length`` positions from ``start`` of request ``request`` that a step computes."""

    request: int
    start: int
    length: int


@dataclass(frozen=True, kw_only=True)
class Step:
    """One engine step: ``spans`` in the model runner's order, ``cached`` each request's positions taken from the
    prefix cache, ``preempted`` the requests it evicts, ``launch_tokens`` the token count it is launched at, and
    ``accepted`` the draft tokens the step accepted of each span that verifies drafts."""

    step: int
    spans: tuple[Span, ...]
    cached: Mapping[int, int]
    preempted: tuple[int, ...]
    launch_tokens: int
    accepted: Mapping[int, int]

    def padded_draft(self, span: Span) -> bool:
        """V2 sometimes extends a single remaining input to a full verification.

        A newly added or resumed row has no proposals. The scheduler marks
        its placeholder slots as drafts and the runner initializes them to
        zero. The first span starts at zero or its newly cached prefix.
        """
        return span.request in self.accepted and span.start == self.cached.get(span.request, 0)


@dataclass(frozen=True, kw_only=True)
class Finish:
    request: int
    after_step: int
    reason: Literal["stop", "length", "abort"]


@dataclass(frozen=True, kw_only=True)
class Boundary:
    """The KV state is copied out before step ``before_step``: replay block ``boundary`` starts there."""

    boundary: int
    before_step: int


@dataclass(frozen=True, kw_only=True)
class Close:
    before_step: int


Record = Header | Arrive | Step | Finish | Boundary | Close

KINDS: Mapping[str, type[Record]] = {"header": Header, "arrive": Arrive, "step": Step, "finish": Finish,
                                     "boundary": Boundary, "close": Close}
_KIND = {cls: kind for kind, cls in KINDS.items()}


def write(record: Record) -> bytes:
    """The record's one spelling: canonical JSON (sorted keys, no spaces, ASCII) and a newline."""
    fields = _encoder(cast(Hashable, type(record)))(record)
    if isinstance(record, Arrive) and not record.salted:
        del fields["salted"]  # Preserve the canonical spelling of every unsalted archive.
    return json.dumps({"kind": _KIND[type(record)], **fields}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode() + b"\n"


def parse(line: bytes) -> Record:
    """The record ``line`` spells. Refused ``advice-malformed`` for anything but `write`'s output, and
    ``sampling-unseeded`` for a sampling request without a seed."""
    try:
        doc = json.loads(line)
    except ValueError as e:
        raise Refused("advice-malformed", f"not JSON: {e}") from e
    if not isinstance(doc, dict) or doc.get("kind") not in KINDS:
        raise Refused("advice-malformed", f"a record's kind is one of {', '.join(KINDS)}")
    kind = doc.pop("kind")
    if kind == "arrive":
        doc.setdefault("salted", False)
    record = _decode(KINDS[kind], doc, kind)
    if write(record) != line:
        raise Refused("advice-malformed", f"a {kind} record not in its one spelling")
    return record


def check_served(header: Header, configuration: Configuration, pins: Collection[str]) -> None:
    """Refuse a header that is not ``configuration`` served with every one of ``pins`` armed: ``card-mismatch``,
    ``build-mismatch``, ``setting-mismatch`` or ``pin-missing``, naming the first difference."""
    c = configuration
    if header.configuration != c.name:
        raise Refused("setting-mismatch", f"the header names configuration {header.configuration!r}, not {c.name!r}")
    if len(header.devices) != c.world:
        raise Refused("setting-mismatch", f"{len(header.devices)} ranks served, the configuration has {c.world}")
    for rank, d in enumerate(header.devices):
        if d.name not in c.card.drivers or d.capability != c.card.capability or d.sms != c.card.sms:
            raise Refused("card-mismatch", f"rank {rank}: {d.name} (cc {d.capability[0]}.{d.capability[1]}, {d.sms} SMs) "
                                           f"is not a {c.card.sku}")
    if header.vllm != c.build.vllm:
        raise Refused("build-mismatch", f"vLLM {header.vllm} served, the configuration's is {c.build.vllm}")
    for library, version in c.build.libraries.items():
        if header.libraries.get(library) != version:
            raise Refused("build-mismatch", f"{library} {header.libraries.get(library)} served, the configuration's is "
                                            f"{version}")
    for field, got, want in (("mode", header.mode, c.mode), ("kv_cache_dtype", header.kv_cache_dtype, c.kv_cache_dtype),
                             ("drafting", header.drafting, c.drafting), ("capture_sizes", header.capture_sizes,
                                                                         c.capture_sizes),
                             ("engine", dict(header.engine), dict(c.engine)),
                             ("environment", dict(header.environment), dict(c.environment))):
        if got != want:
            raise Refused("setting-mismatch", f"{field}: {got!r} served, the configuration's is {want!r}")
    missing = sorted(set(pins) - set(header.pins))
    if missing:
        raise Refused("pin-missing", ", ".join(missing))


@cache
def _fields(tp: type) -> tuple[tuple[str, Any], ...]:
    """Resolve the fixed advice schema once per class. No record or request data is cached."""
    hints = typing.get_type_hints(tp)
    return tuple((f.name, hints[f.name]) for f in dataclasses.fields(tp))


@cache
def _encoder(tp: Any) -> Callable[[Any], Any]:
    """Build one JSON projection per schema type. Only the projection is shared between writes."""
    origin, args = get_origin(tp), get_args(tp)
    if dataclasses.is_dataclass(tp):
        fields = tuple((name, _encoder(hint)) for name, hint in _fields(cast(Hashable, tp)))
        return lambda value: {name: encode(getattr(value, name)) for name, encode in fields}
    if origin in (types.UnionType, typing.Union):
        return lambda value: dict(value) if isinstance(value, Mapping) else _encoder(cast(Hashable, type(value)))(value)
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return lambda value: value.value
    if origin is tuple:
        if args[-1] is Ellipsis:
            element = _encoder(args[0])
            return lambda values: [element(v) for v in values]
        arms = tuple(map(_encoder, args))
        return lambda values: [encode(v) for encode, v in zip(arms, values, strict=True)]
    if origin is Mapping:
        key, item = args
        project = _encoder(item)
        if key is str:
            return lambda value: {k: project(v) for k, v in value.items()}
        return lambda value: [[k, project(v)] for k, v in sorted(value.items())]
    return lambda value: value


def _decode(tp: Any, value: Any, where: str) -> Any:
    if tp is int:
        if type(value) is not int or value < 0:
            raise Refused("advice-malformed", f"{where}: a natural number")
        return value
    origin, args = get_origin(tp), get_args(tp)
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        fields = _fields(tp)
        if not isinstance(value, dict) or len(value) != len(fields) or any(n not in value for n, _ in fields):
            names = ", ".join(n for n, _ in fields)
            raise Refused("advice-malformed", f"{where}: the fields {names}")
        return tp(**{n: _decode(hint, value[n], f"{where}.{n}") for n, hint in fields})
    if origin in (types.UnionType, typing.Union):
        for arm in args:
            try:
                return _decode(arm, value, where)
            except Refused as e:
                if e.reason != "advice-malformed":
                    raise
        raise Refused("advice-malformed", f"{where}: {value!r} is none of {tp}")
    if tp is type(None):
        if value is not None:
            raise Refused("advice-malformed", f"{where}: null")
        return None
    if origin is Literal:
        if value not in args or not isinstance(value, str):
            raise Refused("advice-malformed", f"{where}: one of {', '.join(map(str, args))}")
        return value
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        for member in tp:
            if value == member.value:
                return member
        raise Refused("advice-malformed", f"{where}: one of {', '.join(m.value for m in tp)}")
    if tp is str or tp is bool:
        if type(value) is not tp:
            raise Refused("advice-malformed", f"{where}: a {tp.__name__}")
        return value
    if origin is tuple:
        if not isinstance(value, list) or (args[-1] is not Ellipsis and len(value) != len(args)):
            raise Refused("advice-malformed", f"{where}: a list")
        arms = [args[0]] * len(value) if args[-1] is Ellipsis else list(args)
        return tuple(_decode(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(arms, value)))
    if origin is Mapping:
        key, item = args
        if key is str:
            if not isinstance(value, dict):
                raise Refused("advice-malformed", f"{where}: an object")
            return types.MappingProxyType({k: _decode(item, v, f"{where}.{k}") for k, v in value.items()})
        if not isinstance(value, list) or not all(isinstance(p, list) and len(p) == 2 for p in value):
            raise Refused("advice-malformed", f"{where}: a list of [key, value] pairs")
        pairs = [(_decode(key, k, f"{where} key"), _decode(item, v, f"{where}[{k!r}]")) for k, v in value]
        if len({k for k, _ in pairs}) != len(pairs):
            raise Refused("advice-malformed", f"{where}: a key twice")
        return types.MappingProxyType(dict(pairs))
    raise TypeError(f"advice cannot decode {tp!r}")
