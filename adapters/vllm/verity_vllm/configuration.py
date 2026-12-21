"""What is served, every part stated: the only way to get a `Configuration` is `load`, from supported.toml."""

from __future__ import annotations

import enum
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast, get_args

from .errors import Refused

SUPPORTED = Path(__file__).resolve().parent.parent / "supported.toml"
CARDS = Path(__file__).resolve().parents[3] / "calibration" / "hardware" / "cards"

KvFormat = Literal["bf16", "fp8"]
Setting = int | str | bool | Mapping[str, str]


class Mode(enum.Enum):
    DEFAULT = "default"
    BATCH_INVARIANT = "batch-invariant"


@dataclass(frozen=True, kw_only=True)
class Card:
    """A GPU model as its data sheet states it; ``drivers`` are the names its driver reports for it, ``capability`` the
    (major, minor) its architecture ``sm_<major><minor>[a|f]`` names, ``memory`` the bytes of device memory a program
    gets (``store.dram``)."""

    sku: str
    arch: str
    capability: tuple[int, int]
    sms: int
    drivers: tuple[str, ...]
    memory: int


@dataclass(frozen=True, kw_only=True)
class Hub:
    """A hub repository at its full commit ``revision``."""

    repo: str
    revision: str


@dataclass(frozen=True, kw_only=True)
class Generated:
    """Weights drawn from ``seed`` in the formats of the configuration ``base``'s checkpoint: its config.json with
    ``sizes``' keys replaced and its lists of one entry a layer cut with them, and its tokenizer."""

    base: str
    seed: int
    sizes: Mapping[str, int]


@dataclass(frozen=True, kw_only=True)
class Checkpoint:
    """The served weights: a directory whose config.json's digest is ``config_sha512``, which vLLM loads; ``source``
    is what wrote it."""

    config_sha512: str
    source: Hub | Generated


@dataclass(frozen=True, kw_only=True)
class Build:
    """``vllm`` is the full commit of the vLLM that serves; ``libraries`` the version of each kernel library it loads;
    ``extensions`` the digest of the sources of each extension built for it, by the name of the pin that arms it
    (canonical-dsa-topk's: ``serving_kernels/dsa_topk/build_ext.py``'s ``digest``)."""

    vllm: str
    libraries: Mapping[str, str]
    extensions: Mapping[str, str]


@dataclass(frozen=True, kw_only=True)
class Drafting:
    """Speculative decoding: ``tokens`` drafted a step by ``method``, a drafter's name (`compiler.programs.DRAFTERS`)."""

    method: str
    tokens: int


@dataclass(frozen=True, kw_only=True)
class Configuration:
    """``capture_sizes`` are the token counts CUDA graphs are captured at, () for eager serving; ``engine`` the engine
    settings and ``environment`` the variables that change what vLLM computes."""

    name: str
    checkpoint: Checkpoint
    card: Card
    build: Build
    mode: Mode
    world: int
    kv_cache_dtype: KvFormat
    drafting: Drafting | None
    capture_sizes: tuple[int, ...]
    engine: Mapping[str, Setting]
    environment: Mapping[str, str]

    def engine_size(self, key: str) -> int:
        return _positive(self.engine, key, f"{self.name}.engine")


def load(name: str) -> Configuration:
    """The configuration ``name`` of supported.toml, its card read from its data sheet. An entry with ``like`` is the
    entry it names with its own fields in place of that one's. A capture grid may instead extend the inherited
    grid with ``capture_sizes = {add = [...]}``. Refused
    ``configuration-unsupported`` for a name the file lacks, ``configuration-malformed`` naming the field otherwise."""
    return read(name, SUPPORTED, CARDS)


def resolve_entry(entries: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Resolve a declaration for both the adapter and the benchmark's checkpoint identity."""
    entry = _table(entries, name, name)
    fields: tuple[str, ...] = ("checkpoint", "card", "build", "mode", "world", "kv_cache_dtype", "drafting",
                               "capture_sizes", "engine", "environment")
    if "like" in entry:
        like = _str(entry, "like", name)
        if like not in entries or "like" in _table(entries, like, f"{name}.like"):
            raise Refused("configuration-malformed", f"{name}.like: {like!r} is no entry of its own")
        parent = entries[like]
        extension = entry.get("capture_sizes")
        entry = {**parent, **entry}
        fields = (*fields, "like")
        if isinstance(extension, dict):
            _keys(extension, f"{name}.capture_sizes", ("add",))
            extra = _sizes(extension["add"], name)
            base = _sizes(parent.get("capture_sizes"), like)
            if not extra or set(base).intersection(extra):
                raise Refused("configuration-malformed", f"{name}.capture_sizes: add only new sizes")
            entry["capture_sizes"] = sorted((*base, *extra))
    _keys(entry, name, fields)
    return entry


def read(name: str, supported: Path, cards: Path) -> Configuration:
    """`load` from the file ``supported`` and the data sheets in ``cards``."""
    entries = _toml(supported)
    if name not in entries:
        raise Refused("configuration-unsupported", f"{name!r}: {supported.name} lists {', '.join(sorted(entries)) or 'none'}")
    entry = resolve_entry(entries, name)
    build = _table(entry, "build", name)
    built = _table(build, "extensions", f"{name}.build")
    _keys(build, f"{name}.build", ("vllm", "libraries", "extensions"))
    return Configuration(
        name=name,
        checkpoint=_checkpoint(_table(entry, "checkpoint", name), f"{name}.checkpoint"),
        card=card(_str(entry, "card", name), cards),
        build=Build(vllm=_hex(build, "vllm", 40, f"{name}.build"),
                    libraries=_strings(_table(build, "libraries", f"{name}.build"), f"{name}.build.libraries"),
                    extensions={k: _hex(built, k, 128, f"{name}.build.extensions") for k in built}),
        mode=_mode(entry, name),
        world=_positive(entry, "world", name),
        kv_cache_dtype=_kv(entry, name),
        drafting=_drafting(entry, name),
        capture_sizes=_sizes(entry["capture_sizes"], name),
        engine=_settings(_table(entry, "engine", name), f"{name}.engine"),
        environment=_strings(_table(entry, "environment", name), f"{name}.environment"))


def card(sku: str, cards: Path) -> Card:
    """The card ``sku`` from its data sheet ``cards/<sku>.toml``: its architecture, SM count, driver names and memory."""
    where = f"card {sku}"
    path = cards / f"{sku}.toml"
    if not path.is_file():
        raise Refused("configuration-malformed", f"{where}: no data sheet {path.name} in {cards}")
    sheet = _toml(path)
    if sheet.get("kind") != "gpu" or sheet.get("sku") != sku:
        raise Refused("configuration-malformed", f"{where}: {path.name} is not the data sheet of the GPU {sku}")
    sm = _table(sheet, "sm", where)
    count = _table(sm, "count", f"{where}.sm")
    drivers = sheet.get("driver")
    if not isinstance(drivers, list) or not drivers or not all(isinstance(d, dict) and isinstance(d.get("value"), str)
                                                                 for d in drivers):
        raise Refused("configuration-malformed", f"{where}.driver: a list of {{ value, source }} naming the driver's names")
    arch = _str(sheet, "arch", where)
    if (m := re.fullmatch(r"sm_(\d+)(\d)[af]?", arch)) is None:
        raise Refused("configuration-malformed", f"{where}.arch: sm_<major><minor>, then a or f, not {arch!r}")
    dram = _table(_table(sheet, "store", where), "dram", f"{where}.store")
    return Card(sku=sku, arch=arch, capability=(int(m[1]), int(m[2])), sms=_positive(count, "value", f"{where}.sm.count"),
                drivers=tuple(d["value"] for d in drivers), memory=_positive(dram, "value", f"{where}.store.dram"))


def _checkpoint(table: Mapping[str, Any], where: str) -> Checkpoint:
    source: Hub | Generated
    if "base" in table:
        _keys(table, where, ("config_sha512", "base", "seed", "sizes"))
        sizes = _table(table, "sizes", where)
        source = Generated(base=_str(table, "base", where), seed=_natural(table, "seed", where),
                           sizes=MappingProxyType({k: _positive(sizes, k, f"{where}.sizes") for k in sizes}))
    else:
        _keys(table, where, ("config_sha512", "repo", "revision"))
        source = Hub(repo=_str(table, "repo", where), revision=_hex(table, "revision", 40, where))
    return Checkpoint(config_sha512=_hex(table, "config_sha512", 128, where), source=source)


def _toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise Refused("configuration-malformed", f"{path.name}: {e}") from e


def _keys(table: Mapping[str, Any], where: str, keys: tuple[str, ...]) -> None:
    missing, unknown = sorted(set(keys) - set(table)), sorted(set(table) - set(keys))
    if missing or unknown:
        said = "; ".join(x for x in (missing and f"missing {', '.join(missing)}", unknown and f"unknown {', '.join(unknown)}")
                         if x)
        raise Refused("configuration-malformed", f"{where}: {said}")


def _table(table: Mapping[str, Any], key: str, where: str) -> dict[str, Any]:
    value = table.get(key)
    if not isinstance(value, dict):
        raise Refused("configuration-malformed", f"{where}.{key}: a table")
    return value


def _str(table: Mapping[str, Any], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise Refused("configuration-malformed", f"{where}.{key}: a string")
    return value


def _hex(table: Mapping[str, Any], key: str, digits: int, where: str) -> str:
    value = _str(table, key, where)
    if len(value) != digits or value.strip("0123456789abcdef"):
        raise Refused("configuration-malformed", f"{where}.{key}: {digits} lowercase hex digits")
    return value


def _positive(table: Mapping[str, Any], key: str, where: str) -> int:
    value = table.get(key)
    if type(value) is not int or value < 1:
        raise Refused("configuration-malformed", f"{where}.{key}: a positive integer")
    return value


def _natural(table: Mapping[str, Any], key: str, where: str) -> int:
    value = table.get(key)
    if type(value) is not int or value < 0:
        raise Refused("configuration-malformed", f"{where}.{key}: a natural number")
    return value


def _mode(entry: Mapping[str, Any], where: str) -> Mode:
    value = entry.get("mode")
    for mode in Mode:
        if value == mode.value:
            return mode
    raise Refused("configuration-malformed", f"{where}.mode: one of {', '.join(m.value for m in Mode)}")


def _kv(entry: Mapping[str, Any], where: str) -> KvFormat:
    value = entry.get("kv_cache_dtype")
    if value not in get_args(KvFormat):
        raise Refused("configuration-malformed", f"{where}.kv_cache_dtype: one of {', '.join(get_args(KvFormat))}")
    return cast(KvFormat, value)


def _drafting(entry: Mapping[str, Any], where: str) -> Drafting | None:
    value = entry.get("drafting")
    if value == "none":
        return None
    if not isinstance(value, dict):
        raise Refused("configuration-malformed", f"{where}.drafting: \"none\" or a table of method and tokens")
    _keys(value, f"{where}.drafting", ("method", "tokens"))
    if not isinstance(value["method"], str) or not value["method"]:
        raise Refused("configuration-malformed", f"{where}.drafting.method: a drafter's name")
    return Drafting(method=value["method"], tokens=_positive(value, "tokens", f"{where}.drafting"))


def _sizes(value: Any, where: str) -> tuple[int, ...]:
    if (not isinstance(value, list) or not all(type(v) is int and v > 0 for v in value)
            or any(a >= b for a, b in zip(value, value[1:]))):
        raise Refused("configuration-malformed", f"{where}.capture_sizes: positive integers in increasing order")
    return tuple(value)


def _strings(table: Mapping[str, Any], where: str) -> Mapping[str, str]:
    bad = sorted(k for k, v in table.items() if not isinstance(v, str))
    if bad:
        raise Refused("configuration-malformed", f"{where}: {', '.join(bad)} not a string")
    return MappingProxyType(dict(table))


def _settings(table: Mapping[str, Any], where: str) -> Mapping[str, Setting]:
    bad = sorted(k for k, v in table.items() if not isinstance(v, int | str | bool) and not (
        isinstance(v, dict) and all(isinstance(x, str) for x in v.values())))
    if bad:
        raise Refused("configuration-malformed", f"{where}: {', '.join(bad)} not an integer, string, boolean or table "
                                                 f"of strings")
    return MappingProxyType({k: MappingProxyType(v) if isinstance(v, dict) else v for k, v in table.items()})
