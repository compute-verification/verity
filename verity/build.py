"""The deployment configuration: the public file a run starts from (`verity run CONFIG`), which
`verity config new | check | hash` writes, checks and hashes.

    format = "verity/config/v0"
    protocols = ["sampled-proofs", "pouw", "inference-only"]    the subprotocols, by their names
    [workload]  name, params                         the computation audited, and its public shape
    [service]   law                                  the proof system's sampling design (no ε, δ or threshold)
    [program]   commit                               the commit of the auditor-trusted code the parties run
    [params."<id>"]                                  a listed subprotocol's public structural parameters
    [[party]]   name, machine, principal, address    machine: `local`, or a name `verity run --on` gives;
                                                     address: `HOST:PORT`, where the party listens (`runner.dials`)
    [[pin]]     party, protocol, scheme, key-sha512  an auditor's device key, optional: see below
    [[channel]] from, to, messages, after            after: the messages sent before this channel's

A file states only its choices: a subprotocol's parameters and the workload's default to what the subprotocol or the
workload declares (``default_params``), and `check` returns the configuration with them filled, which is what the hash
covers, so stating a default changes no hash.

The subprotocols a configuration lists that the composite takes (a `Component`'s ``product``) are exactly one
composite's (`COMPOSITES`): onsite's, or remote's (SPOT, the inference-only policy and Pearl+'s run verdict,
``pearl-plus``, which is onsite's work too). Protocol soundness covers only those two, and `check` refuses any other
set (``composite``), H1's development composite's among them.

What a protocol declares (`Component`: its id, the workload hooks it needs, the subprotocols it requires, its parties and
channels as its manifest's `Role`s and `Channel`s, the parties that must share a machine, its parameters' schema and the
sampling designs it runs under) and what a workload declares (`Workload`: the hooks it provides, its parties as `Role`s,
its parameters' schema) are handed in by the caller: this module imports no protocol and no workload. `check` refuses by
name (`verity.channel.Refused`) an unknown key or version, a subprotocol whose requirements aren't listed or are
listed after it, or whose needs the workload doesn't provide, a set of subprotocols that is no composite's, a party or channel other than the
declared ones, and a placement the declarations forbid.

A pin is the key the auditor pinned for one of its devices: the party as the configuration names it (never a host,
which the deploy bindings hold), the listed subprotocol whose sessions the key signs (one party may hold a key for each),
the signature scheme's id (`SCHEMES`) and the SHA-512 of the public key, 128 lowercase hex digits. `check` refuses by name
a malformed hash (``pin-hash``), an unknown scheme (``pin-scheme``), a party the configuration doesn't list
(``pin-party``) or that isn't the auditor's (``pin-principal``), a subprotocol that isn't listed or doesn't declare the
party (``pin-protocol``), and a second pin of one party for one subprotocol (``repeated-pin``). The checked
configuration holds its pins sorted by party and subprotocol, and no ``pin`` key when the file states none, so a
configuration without pins hashes as one of a format without them would. The pins are inside what the hash covers.

A configuration of a spec on the loop, a list or a spec that is none (registration, PoUS's setup, Pearl+'s run), is of
the format ``verity/config/v1`` (`LIST_FORMAT`), checked by `check_list`:

    format = "verity/config/v1"
    protocol = ID                                    the spec, by its id (``verity/remote/v1``)
    [params."ENTRY-ID"]                              the auditor's parameters of the list's entry ENTRY-ID: keys of
                                                     the entry's parameters, fixed before any serving
    [params]                                         where the spec is no list, the auditor's keys of its own parameters
    [[party]]   name, machine, principal, address    each party of the spec, as `build` gives it; address: a
                                                     port of 0 is one its starter binds (`verity run`)

It has no channel (the spec's order says who sends to whom) and no workload (what a run is about is the prover's first
message). An entry's parameters in a run are its table's keys and the bindings' (`verity run`'s ``params``), which
state none of its table's; so are those of a spec that is no list. `check_list` refuses by name what `check` does of the keys, the format and the parties, an
id that is no list's (``unknown-protocol``), a party the list's spec doesn't have (``unknown-party``) or lacks
(``missing-party``), and a table of parameters under an id that is no entry of the list (``unknown-entry``). The
checked configuration holds the tables in the list's order, an empty one left out, and no ``params`` where it states
none, so a file without them hashes as before; the tables are inside what the hash covers.

`build` gives the protocol a checked configuration of this format states, as the runtime runs it: one spec, each
party of which is the one loop (`verity.runtime.loop`).

The canonical form is canonical JSON of the checked configuration (sorted keys, no whitespace, UTF-8, no float), and its
hash is SHA-512 of that form without the transport-only fields (`TRANSPORT`: a party's address), so moving a listener
changes no hash.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from verity.protocol import Channel, ProtocolDef, Role
from verity.channel import Refused
from verity.runtime import loop

FORMAT = "verity/config/v0"
LIST_FORMAT = "verity/config/v1"
#: the transport-only fields, by table: hashed out, so that they can change without changing the configuration
TRANSPORT = {"party": ("address",)}
TOP = ("channel", "format", "params", "party", "pin", "program", "protocols", "service", "workload")
#: a list's configuration's keys, and those required
LIST_TOP = ("format", "params", "party", "protocol")
LIST_REQUIRED = ("format", "party", "protocol")
#: the top-level keys a file must state: the rest default (``params``: each subprotocol's own; ``pin``: none)
REQUIRED = ("channel", "format", "party", "program", "protocols", "service", "workload")
PARTY = ("machine", "name", "principal", *TRANSPORT["party"])
PIN = ("key-sha512", "party", "protocol", "scheme")
CHANNEL = ("after", "from", "messages", "to")
#: the signature schemes a pinned key may be of, by id: LMS over SHA-512 (`verity.commitments.domains`'s
#: ``LMS_SHA512_N64_W1_H20``, which this module doesn't load)
SCHEMES = ("lms-sha512/n64-w1-h20/v0",)
#: the principal whose devices a pin may name
AUDITOR = "auditor"
LOCAL = "local"
#: the composites, by id: the subprotocols each composes, by name (`Core.Composites.ofIds`): onsite and remote (v1,
#: Pearl+'s run verdict the work of each), the only two protocol soundness covers
COMPOSITES = {"verity/onsite/v1": ("bandwidth", "inference-only", "network-attester", "pearl-plus", "pous",
                                    "sampled-proofs", "wipe"),
              "verity/remote/v1": ("inference-only", "pearl-plus", "sampled-proofs")}
_COMMIT = re.compile(r"[0-9a-f]{40}")
_NAME = re.compile(r"[a-z][a-z0-9-]*")
_SHA512 = re.compile(r"[0-9a-f]{128}")


def _no_params(params: Mapping[str, Any]) -> dict[str, Any]:
    if params:
        raise Refused("unknown-key", f"this subprotocol takes no parameters, not {sorted(params)}")
    return {}


@dataclass(frozen=True)
class Component:
    """What a protocol declares for a configuration. ``params`` checks its parameters (the file's, over
    ``default_params``) and returns them normalized; ``sampling_design`` refuses a sampling design the subprotocol can't run under
    (raising `Refused`), given its checked parameters; ``product``: whether the composite takes it (`COMPOSITES`)."""

    name: str
    id: str
    parties: tuple[Role, ...]
    channels: tuple[Channel, ...] = ()
    needs: frozenset[str] = frozenset()
    requires: tuple[str, ...] = ()
    colocated: tuple[tuple[str, str], ...] = ()
    product: bool = True
    params: Callable[[Mapping[str, Any]], dict[str, Any]] = _no_params
    default_params: Mapping[str, Any] = field(default_factory=dict)
    sampling_design: Callable[[str, Mapping[str, Any]], None] | None = None
    default_sampling_design: str | None = None


@dataclass(frozen=True)
class Workload:
    """What a workload declares: the hooks it provides protocols (``windows``, ``ingress-relay``, ...), its parties, and
    its parameters' schema (``params`` over ``default_params``, as for `Component`)."""

    name: str
    provides: frozenset[str]
    parties: tuple[Role, ...]
    params: Callable[[Mapping[str, Any]], dict[str, Any]]
    default_params: Mapping[str, Any] = field(default_factory=dict)


def parse(text: str) -> dict[str, Any]:
    """The TOML ``text`` as a dict, its syntax refused by name."""
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise Refused("toml", str(e)) from None


def _keys(where: str, got: Mapping[str, Any], allowed: Iterable[str], required: Iterable[str] = ()) -> None:
    if not isinstance(got, Mapping):
        raise Refused("type", f"{where} is a table, not {type(got).__name__}")
    if extra := sorted(set(got) - set(allowed)):
        raise Refused("unknown-key", f"{where}: {', '.join(extra)} (known: {', '.join(sorted(allowed))})")
    if missing := [k for k in required if k not in got]:
        raise Refused("missing-key", f"{where}: {', '.join(missing)}")


def _str(where: str, v: Any) -> str:
    if not isinstance(v, str) or not v:
        raise Refused("type", f"{where} is a non-empty string, not {v!r}")
    return v


def _names(where: str, v: Any) -> tuple[str, ...]:
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
        raise Refused("type", f"{where} is a list of names, not {v!r}")
    if len(set(v)) != len(v):
        raise Refused("repeated", f"{where} names one twice: {v}")
    return tuple(v)


def _plain(where: str, v: Any) -> None:
    """A value is a string, an integer, a boolean, a list or a table of them: never a float or a date."""
    if isinstance(v, bool | int | str):
        return
    if isinstance(v, float):
        raise Refused("float", f"{where} = {v!r}: a configuration holds integers and exact ratios as strings, no float")
    if isinstance(v, list):
        for i, x in enumerate(v):
            _plain(f"{where}[{i}]", x)
    elif isinstance(v, Mapping):
        for k, x in v.items():
            _plain(f"{where}.{k}", x)
    else:
        raise Refused("type", f"{where} = {v!r}: not a string, integer, boolean, list or table")


def declared(components: Sequence[Component],
             workload: Workload) -> tuple[dict[str, Role], dict[tuple[str, str], Channel]]:
    """The parties (name -> `Role`) and channels ((sender, receiver) -> `Channel`) that ``components`` and ``workload``
    declare between them. Two declarations of one party must agree on its principal and cardinality, and it needs what
    either needs; two of one channel are its union, under the tighter latency bound."""
    parties: dict[str, Role] = {}
    channels: dict[tuple[str, str], Channel] = {}
    for who, roles in ((workload.name, workload.parties), *((c.name, c.parties) for c in components)):
        for r in roles:
            if (old := parties.get(r.name)) is not None:
                if (old.principal, old.per) != (r.principal, r.per):
                    raise ValueError(f"{who} declares party {r.name} as {r.principal} per {r.per}, another declaration "
                                     f"as {old.principal} per {old.per}")
                r = replace(old, needs=tuple(dict.fromkeys(old.needs + r.needs)))
            parties[r.name] = r
    for c in components:
        for ch in c.channels:
            if (old := channels.get((ch.sender, ch.receiver))) is not None:
                bounds = [b for b in (old.latency_ms, ch.latency_ms) if b is not None]
                ch = replace(old, messages=tuple(dict.fromkeys(old.messages + ch.messages)),
                             after=tuple(dict.fromkeys(old.after + ch.after)), latency_ms=min(bounds, default=None),
                             carries_coins=old.carries_coins or ch.carries_coins)
            channels[ch.sender, ch.receiver] = ch
    carried = {m for ch in channels.values() for m in ch.messages}
    for ch in channels.values():
        if unknown := [m for m in ch.after if m not in carried]:
            raise ValueError(f"channel {ch.sender} -> {ch.receiver} is after {unknown}, which no channel carries")
        if unknown := [p for p in (ch.sender, ch.receiver) if p not in parties]:
            raise ValueError(f"channel {ch.sender} -> {ch.receiver} names undeclared parties {unknown}")
    return parties, channels


def check(cfg: Mapping[str, Any], components: Mapping[str, Component],
          workloads: Mapping[str, Workload]) -> dict[str, Any]:
    """``cfg`` checked against the declarations (by subprotocol name and by workload name), or `Refused` by name; the
    checked configuration, each parameter table as its schema normalizes it over its defaults.

    The order of ``protocols`` means two things. A subprotocol another requires is listed earlier than it (``order``).
    Where two schemes wrap one site, the earlier-listed is the outer."""
    _format(cfg, FORMAT)
    _keys("the configuration", cfg, TOP, REQUIRED)
    _plain("the configuration", cfg)
    names = _names("protocols", cfg["protocols"])
    if not names:
        raise Refused("no-protocol", "protocols lists no subprotocol")
    if unknown := [n for n in names if n not in components]:
        raise Refused("unknown-protocol", f"{', '.join(unknown)} (known: {', '.join(components)})")
    listed = [components[n] for n in names]
    for c in listed:
        if missing := [r for r in c.requires if r not in names]:
            raise Refused("requires", f"{c.name} requires {', '.join(missing)}, which protocols doesn't list")
    for i, c in enumerate(listed):
        if later := [r for r in c.requires if names.index(r) > i]:
            raise Refused("order", f"{c.name} requires {', '.join(later)}, so protocols lists {', '.join(later)} "
                                   f"before {c.name}")
    composite(names, components)
    _keys("[workload]", cfg["workload"], ("name", "params"), ("name",))
    wname = _str("workload.name", cfg["workload"]["name"])
    if wname not in workloads:
        raise Refused("unknown-workload", f"{wname} (known: {', '.join(workloads)})")
    workload = workloads[wname]
    for c in listed:
        if lacks := sorted(c.needs - workload.provides):
            raise Refused("needs", f"{c.name} needs {', '.join(lacks)} from the workload, which {wname} doesn't provide "
                                   f"(it provides {', '.join(sorted(workload.provides)) or 'nothing'})")
    wparams = workload.params({**workload.default_params, **_table("[workload.params]",
                                                                   cfg["workload"].get("params", {}))})
    given = _table("[params]", cfg.get("params", {}))
    _keys("[params]", given, [c.id for c in components.values()])
    if extra := sorted(set(given) - {c.id for c in listed}):
        raise Refused("unknown-params", f"[params] for {', '.join(extra)}, which protocols doesn't list")
    params = {c.id: c.params({**c.default_params, **_table(f"[params.\"{c.id}\"]", given.get(c.id, {}))})
              for c in listed}
    _keys("[service]", cfg["service"], ("law",), ("law",))
    sampling_design = _str("service.law", cfg["service"]["law"])
    for c in listed:
        if c.sampling_design is not None:
            c.sampling_design(sampling_design, params[c.id])
    _keys("[program]", cfg["program"], ("commit",), ("commit",))
    if not _COMMIT.fullmatch(str(cfg["program"]["commit"])):
        raise Refused("commit", f"[program] commit is a 40-hex git commit, not {cfg['program']['commit']!r}")
    try:
        parties, channels = declared(listed, workload)
    except ValueError as e:
        raise Refused("declaration", str(e)) from None
    got = _parties(cfg["party"], parties)
    pins = _pins(cfg.get("pin", []), got, listed)
    links = _channels(cfg["channel"], channels)
    for c in listed:
        for a, b in c.colocated:
            if got[a]["machine"] != got[b]["machine"]:
                raise Refused("placement", f"{c.name} runs {a} and {b} on one machine, not on {got[a]['machine']} and "
                                           f"{got[b]['machine']}")
    out = {**{k: v for k, v in cfg.items() if k != "pin"}, "protocols": list(names), "params": params,
           "workload": {"name": wname, "params": wparams}, "party": list(got.values()), "channel": links}
    return {**out, "pin": pins} if pins else out


def format_of(cfg: Mapping[str, Any]) -> str:
    """The configuration's format, `FORMAT` or `LIST_FORMAT`; any other refused by name (``unknown-version``,
    ``unknown-format``)."""
    _keys("the configuration", cfg, cfg if isinstance(cfg, Mapping) else (), ("format",))
    fmt = _str("format", cfg["format"])
    if fmt not in (FORMAT, LIST_FORMAT):
        if fmt.startswith(FORMAT.rsplit("/", 1)[0] + "/"):
            raise Refused("unknown-version", f"format {fmt!r}: this verity reads {FORMAT} and {LIST_FORMAT}")
        raise Refused("unknown-format", f"format {fmt!r}, not {FORMAT} or {LIST_FORMAT}")
    return fmt


def _format(cfg: Any, want: str) -> str:
    """``want``, where ``cfg`` states its format and it is ``want``; refused by name where it states another."""
    if isinstance(cfg, Mapping) and "format" in cfg and (fmt := format_of(cfg)) != want:
        raise Refused("unknown-version", f"format {fmt!r}: {'`check_list`' if fmt == LIST_FORMAT else '`check`'} reads it, "
                                         f"not this check of {want}")
    return want


def check_list(cfg: Mapping[str, Any], parties: Callable[[str], Mapping[str, str]],
               entries: Callable[[str], Sequence[str]] | None = None) -> dict[str, Any]:
    """The list's configuration ``cfg`` (module docstring) checked, or `Refused` by name. ``parties(id)`` gives the
    parties of the list ``id``, each with its principal, as its spec has them (`build`'s `ProtocolDef`), and refuses
    an id that is no list's (``unknown-protocol``); ``entries(id)`` its entries' ids in its order, asked only where
    ``cfg`` states parameters."""
    fmt = _format(cfg, LIST_FORMAT)
    _keys("the configuration", cfg, LIST_TOP, LIST_REQUIRED)
    _plain("the configuration", cfg)
    id = _str("protocol", cfg["protocol"])
    got = _parties(cfg["party"], {p: Role(p, principal) for p, principal in parties(id).items()},
                   f"the spec of {id} has no such party", least=0)
    params = list_params(cfg.get("params", {}), (lambda: entries(id)) if entries else lambda: ())
    return {"format": fmt, "protocol": id, **({"params": params} if params else {}), "party": list(got.values())}


def list_params(tables: Any, entries: Callable[[], Sequence[str]]) -> dict[str, dict[str, Any]]:
    """A list's ``[params."ENTRY-ID"]`` tables checked against its entries (``entries()``), in the list's order, an
    empty one left out; refused by name (``type``, ``unknown-entry``). Where the spec has no entry, ``[params]`` is
    its own parameters' table, as stated."""
    tables = _table("[params]", tables)
    if not tables:
        return {}
    ids = list(entries())
    if not ids:
        return tables
    if unknown := sorted(set(tables) - set(ids)):
        raise Refused("unknown-entry", f"{', '.join(unknown)}: no entry of the list (its entries: "
                                       f"{', '.join(ids) or 'none'})")
    return {e: t for e in ids if e in tables and (t := _table(f'[params."{e}"]', tables[e]))}


def composite(names: Sequence[str], components: Mapping[str, Component]) -> str:
    """The id of the composite the listed subprotocols ``names`` make (`COMPOSITES`), or `Refused` (``composite``)."""
    taken = sorted(n for n in names if components[n].product)
    for cid, want in COMPOSITES.items():
        if taken == sorted(want):
            return cid
    covered = " and ".join(f"{c} ({', '.join(w)})" for c, w in COMPOSITES.items())
    raise Refused("composite", f"{', '.join(taken) or 'nothing'} is no composite's subprotocols: protocol soundness "
                               f"covers only {covered}")


def build(cfg: Mapping[str, Any], host: Sequence[str], **bounds: Any) -> ProtocolDef:
    """The protocol the configuration ``cfg`` states (``protocol``), as a run takes it: the spec under that id
    that the command ``host`` hosts (`product spec`, `Core.Composites.specs`), each party of it the one loop
    (`verity.runtime.loop.protocol`). The command is handed in, and ``bounds`` are the run's own
    (`verity.runtime.loop.Hosted`'s: ``max_body``, ``latency_ms``, and ``subparties``, the subparties a party runs as,
    which the deployment says and no spec names)."""
    return loop.protocol(loop.Hosted.of(tuple(host), cfg["protocol"], **bounds))


def _table(where: str, v: Any) -> dict[str, Any]:
    if not isinstance(v, Mapping):
        raise Refused("type", f"{where} is a table, not {type(v).__name__}")
    return dict(v)


def _address(v: Any, least: int = 1) -> bool:
    """Whether ``v`` is ``HOST:PORT``, its port from ``least`` to 65535 (a list's: from 0, a port its starter binds)."""
    host, sep, port = v.rpartition(":") if isinstance(v, str) else ("", "", "")
    return bool(sep and host and port.isdigit() and least <= int(port) < 65536)


def _parties(entries: Any, declared_parties: Mapping[str, Role],
             declares: str = "no listed subprotocol or the workload declares it", least: int = 1) -> dict[str, dict]:
    if not isinstance(entries, list):
        raise Refused("type", "[[party]] is an array of tables")
    got: dict[str, dict] = {}
    for i, p in enumerate(entries):
        _keys(f"[[party]] {i}", p, PARTY, ("machine", "name", "principal"))
        name = _str(f"[[party]] {i} name", p["name"])
        if name in got:
            raise Refused("repeated-party", name)
        if name not in declared_parties:
            raise Refused("unknown-party", f"{name}: {declares} (declared: "
                                           f"{', '.join(sorted(declared_parties))})")
        if p["principal"] != (principal := declared_parties[name].principal):
            raise Refused("principal", f"{name} is the {principal}'s, not the {p['principal']}'s")
        if not _NAME.fullmatch(_str(f"party {name} machine", p["machine"])):
            raise Refused("machine", f"party {name}: machine {p['machine']!r} is {LOCAL!r} or a lowercase name")
        if "address" in p and not _address(p["address"], least):
            raise Refused("address", f"party {name}: address is HOST:PORT, a port from {least} to 65535, not "
                                     f"{p['address']!r}")
        got[name] = dict(p)
    if missing := sorted(set(declared_parties) - set(got)):
        raise Refused("missing-party", ", ".join(missing))
    return got


def _pins(entries: Any, parties: Mapping[str, Mapping[str, Any]], listed: Sequence[Component]) -> list[dict]:
    """The pins (module docstring) checked against the configuration's ``parties`` and the ``listed`` subprotocols,
    sorted by party and subprotocol."""
    if not isinstance(entries, list):
        raise Refused("type", "[[pin]] is an array of tables")
    declares = {c.name: {r.name for r in c.parties} for c in listed}
    got: dict[tuple[str, str], dict] = {}
    for i, p in enumerate(entries):
        _keys(f"[[pin]] {i}", p, PIN, PIN)
        party, protocol = _str(f"[[pin]] {i} party", p["party"]), _str(f"[[pin]] {i} protocol", p["protocol"])
        if party not in parties:
            raise Refused("pin-party", f"{party}: the configuration has no such party (its parties: "
                                       f"{', '.join(parties)})")
        if (principal := parties[party]["principal"]) != AUDITOR:
            raise Refused("pin-principal", f"{party} is the {principal}'s: a pin is a key of the {AUDITOR}'s device")
        if party not in declares.get(protocol, ()):
            raise Refused("pin-protocol", f"{party}'s key for {protocol}: no listed subprotocol of that name declares "
                                          f"{party} (those that do: "
                                          f"{', '.join(n for n, ps in declares.items() if party in ps) or 'none'})")
        if (party, protocol) in got:
            raise Refused("repeated-pin", f"{party} for {protocol}")
        if p["scheme"] not in SCHEMES:
            raise Refused("pin-scheme", f"{party} for {protocol}: scheme {p['scheme']!r} (known: {', '.join(SCHEMES)})")
        if not isinstance(p["key-sha512"], str) or not _SHA512.fullmatch(p["key-sha512"]):
            raise Refused("pin-hash", f"{party} for {protocol}: key-sha512 is a public key's SHA-512 in 128 lowercase "
                                      f"hex digits, not {p['key-sha512']!r}")
        got[party, protocol] = dict(p)
    return [got[k] for k in sorted(got)]


def _channels(entries: Any, declared_channels: Mapping[tuple[str, str], Channel]) -> list[dict]:
    """The channels checked against the declared ones, each with its ``after`` as a list (empty when it names none)."""
    if not isinstance(entries, list):
        raise Refused("type", "[[channel]] is an array of tables")
    seen, out = set(), []
    for i, c in enumerate(entries):
        _keys(f"[[channel]] {i}", c, CHANNEL, ("from", "messages", "to"))
        key = (_str(f"[[channel]] {i} from", c["from"]), _str(f"[[channel]] {i} to", c["to"]))
        if key in seen:
            raise Refused("repeated-channel", f"{key[0]} -> {key[1]}")
        seen.add(key)
        want = declared_channels.get(key)
        if want is None:
            raise Refused("undeclared-channel", f"{key[0]} -> {key[1]}: no listed subprotocol declares it")
        messages, after = _names(f"channel {key[0]} -> {key[1]} messages", c["messages"]), _names(
            f"channel {key[0]} -> {key[1]} after", c.get("after", []))
        if set(messages) != set(want.messages) or set(after) != set(want.after):
            raise Refused("channel", f"{key[0]} -> {key[1]} carries {list(want.messages)} after {list(want.after)}, "
                                     f"not {list(messages)} after {list(after)}")
        out.append({**dict(c), "messages": list(messages), "after": list(after)})
    if missing := sorted(set(declared_channels) - seen):
        raise Refused("missing-channel", ", ".join(f"{a} -> {b}" for a, b in missing))
    return out


def canonical(value: Any) -> bytes:
    """Canonical JSON: sorted keys, no whitespace, UTF-8; a float is refused (`_plain`)."""
    _plain("the value", value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def hashed(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """``cfg`` without its transport-only fields (`TRANSPORT`): what the hash covers."""
    out = dict(cfg)
    for table, fields in TRANSPORT.items():
        out[table] = [{k: v for k, v in e.items() if k not in fields} for e in cfg.get(table, [])]
    return out


def digest(cfg: Mapping[str, Any]) -> str:
    """The configuration's hash: SHA-512 of the canonical JSON of `hashed` of the checked configuration, in hex."""
    return hashlib.sha512(canonical(hashed(cfg))).hexdigest()


def new(workload: str, protocols: Sequence[str], components: Mapping[str, Component],
        workloads: Mapping[str, Workload], commit: str, machine: str = LOCAL) -> dict[str, Any]:
    """A configuration of ``protocols`` on ``workload`` that states only its choices: every declared party on
    ``machine``, the declared channels, and the first default sampling design of a listed subprotocol that every listed
    subprotocol runs under; parameters are left to their defaults. Refused by name like `check`, which it passes."""
    if unknown := [n for n in protocols if n not in components]:
        raise Refused("unknown-protocol", f"{', '.join(unknown)} (known: {', '.join(components)})")
    if workload not in workloads:
        raise Refused("unknown-workload", f"{workload} (known: {', '.join(workloads)})")
    listed = [components[n] for n in protocols]
    w = workloads[workload]
    try:
        parties, channels = declared(listed, w)
    except ValueError as e:
        raise Refused("declaration", str(e)) from None
    sampling_design = next((d for d in (c.default_sampling_design for c in listed) if d and _runs_under(d, listed)), "")
    cfg = {"format": FORMAT, "protocols": list(protocols), "workload": {"name": workload},
           "service": {"law": sampling_design}, "program": {"commit": commit},
           "party": [{"name": p, "machine": machine, "principal": r.principal} for p, r in parties.items()],
           "channel": [{"from": c.sender, "to": c.receiver, "messages": list(c.messages),
                        **({"after": list(c.after)} if c.after else {})} for c in channels.values()]}
    check(cfg, components, workloads)
    return cfg


def new_list(id: str, parties: Callable[[str], Mapping[str, str]], machine: str = LOCAL) -> dict[str, Any]:
    """The configuration of the list ``id``, every party of its spec (``parties``, as for `check_list`) on
    ``machine``. Refused by name like `check_list`, which it passes."""
    return check_list({"format": LIST_FORMAT, "protocol": id,
                       "party": [{"name": p, "machine": machine, "principal": principal}
                                 for p, principal in parties(id).items()]}, parties)


def _runs_under(sampling_design: str, listed: Sequence[Component]) -> bool:
    try:
        for c in listed:
            if c.sampling_design is not None:
                c.sampling_design(sampling_design, c.params(dict(c.default_params)))
    except Refused:
        return False
    return True


def _bare(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key)


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{_bare(k)} = {_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(f"no TOML rendering of {v!r}")


def _render_table(lines: list[str], name: str, table: Mapping[str, Any]) -> None:
    lines += ["", f"[{name}]"]
    lines += [f"{_bare(k)} = {_value(v)}" for k, v in table.items() if not isinstance(v, Mapping)]
    for k, v in table.items():
        if isinstance(v, Mapping):
            _render_table(lines, f"{name}.{_bare(k)}", v)


def render(cfg: Mapping[str, Any], header: Sequence[str] = ()) -> str:
    """``cfg`` as TOML text that `parse` reads back to ``cfg``, after ``header``'s comment lines."""
    lines = [f"# {h}" if h else "#" for h in header]
    lines += [f"{k} = {_value(cfg[k])}" for k in ("format", "protocol", "protocols") if k in cfg]
    for k in (k for k in ("workload", "service", "program") if k in cfg):
        _render_table(lines, k, cfg[k])
    if "params" in cfg:
        if all(isinstance(p, Mapping) for p in cfg["params"].values()):
            for pid, p in cfg["params"].items():
                _render_table(lines, f"params.{_bare(pid)}", p)
        else:
            _render_table(lines, "params", cfg["params"])
    for k in ("party", "pin", "channel"):
        for e in cfg.get(k, []):
            lines += ["", f"[[{k}]]", *(f"{_bare(f)} = {_value(v)}" for f, v in e.items())]
    return "\n".join(lines) + "\n"


__all__ = ["AUDITOR", "CHANNEL", "COMPOSITES", "FORMAT", "LOCAL", "PARTY", "PIN", "REQUIRED", "SCHEMES", "TOP",
           "TRANSPORT", "LIST_FORMAT", "LIST_REQUIRED", "LIST_TOP", "Component", "Workload", "canonical", "check",
           "check_list", "composite", "declared", "digest", "format_of", "hashed", "list_params", "new", "new_list", "parse", "render"]
