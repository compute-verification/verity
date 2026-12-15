"""Resolve a spec's deployment and placement without building a host, opening sockets or generating keys."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from verity import build as K
from verity.channel import Refused

BINDINGS = ("params", "party", "path")
PARTY = ("data", "device", "key", "state", "subparties")
SUBPARTY = ("address", "data", "device", "key", "runs")


def placed(cfg: Mapping[str, Any]) -> dict[str, str]:
    return {p["name"]: p["machine"] for p in cfg["party"]}


def select(cfg: Mapping[str, Any], machines: Sequence[str], wanted: Sequence[str] = ()) -> list[str]:
    """Select the requested parties or all parties placed on these machines."""
    at, here = placed(cfg), ", ".join(machines)
    if unknown := [p for p in wanted if p not in at]:
        raise Refused("unknown-party", f"{', '.join(unknown)} (the configuration's: {', '.join(at)})")
    if elsewhere := [p for p in wanted if at[p] not in machines]:
        raise Refused("machine", ", ".join(f"{p} runs on {at[p]}, not {here} (--on)" for p in elsewhere))
    chosen = list(dict.fromkeys(wanted)) or [p for p, m in at.items() if m in machines]
    if not chosen:
        raise Refused("machine", f"the configuration places no party on {here} (its machines: "
                                 f"{', '.join(sorted(set(at.values())))})")
    return chosen


def bindings(path: Path | None, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Check the bindings against the configured parties and resolve paths relative to the bindings file."""
    if path is None:
        return {"party": {}, "path": []}
    got, where = K.parse(path.read_text()), path.resolve().parent
    parties = [p["name"] for p in cfg["party"]]

    def keys(at: str, t: Any, allowed: Sequence[str]) -> dict[str, Any]:
        if not isinstance(t, Mapping):
            raise Refused("binding", f"{path}: {at} is a table")
        if extra := sorted(set(t) - set(allowed)):
            raise Refused("binding", f"{path}: {at} binds {', '.join(extra)} (known: {', '.join(allowed)})")
        return dict(t)

    def file(at: str, v: Any) -> str:
        if not isinstance(v, str) or not v:
            raise Refused("binding", f"{path}: {at} is a path, not {v!r}")
        return str(where / v)

    def device(at: str, t: Mapping[str, Any]) -> dict[str, str]:
        if "device" not in t:
            return {}
        if not isinstance(t["device"], str) or ":" not in t["device"]:
            raise Refused("binding", f"{path}: {at}.device is module:attr, not {t['device']!r}")
        return {"device": t["device"]}

    got = keys("the file", got, BINDINGS)
    paths = got.get("path", [])
    if not isinstance(paths, list):
        raise Refused("binding", f"{path}: path must be a list of directories")
    out: dict[str, Any] = {"path": [file(f"path[{i}]", d) for i, d in enumerate(paths)], "party": {}}
    if "params" in got:
        out["params"] = file("params", got["params"])
    for party, t in keys("[party]", got.get("party", {}), parties).items():
        t = keys(f"[party.{party}]", t, PARTY)
        mine: dict[str, Any] = {k: file(f"party.{party}.{k}", t[k]) for k in ("data", "key", "state") if k in t}
        mine |= device(f"party.{party}", t)
        subs = {}
        entries = t.get("subparties", {})
        if not isinstance(entries, Mapping):
            raise Refused("binding", f"{path}: [party.{party}.subparties] is a table")
        for sub, s in entries.items():
            if sub in parties:
                raise Refused("binding", f"{path}: subparty {sub} already names a party")
            s = keys(f"[party.{party}.subparties.{sub}]", s, SUBPARTY)
            if not K._address(s.get("address"), 0):
                raise Refused("binding", f"{path}: {party}'s subparty {sub} listens at an address, HOST:PORT")
            runs = s.get("runs")
            if not isinstance(runs, list) or not all(isinstance(r, list) and all(type(x) is int for x in r)
                                                     for r in runs):
                raise Refused("binding", f"{path}: {party}'s subparty {sub}'s runs are lists of places, not {runs!r}")
            subs[sub] = {"address": s["address"], "runs": runs,
                         **{k: file(f"{sub}.{k}", s[k]) for k in ("data", "key") if k in s},
                         **device(f"party.{party}.subparties.{sub}", s)}
        if subs:
            mine["subparties"] = subs
        out["party"][party] = mine
    return out


def roles(cfg: Mapping[str, Any], bound: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each role of the run, a party then its subparties, with its party, machine and address."""
    out = {}
    for p in cfg["party"]:
        out[p["name"]] = {"party": p["name"], "machine": p["machine"], "address": p.get("address")}
        for sub, s in bound["party"].get(p["name"], {}).get("subparties", {}).items():
            if sub in out:
                raise Refused("binding", f"subparty {sub} belongs to both {out[sub]['party']} and {p['name']}")
            out[sub] = {"party": p["name"], "machine": p["machine"], "address": s["address"]}
    return out


def state_dir(state: Path, bound: Mapping[str, Any], role: str, party: str) -> Path:
    """Only the role named after its party can use that party's shared state directory."""
    mine = bound["party"].get(party, {})
    return Path(mine["state"]) if role == party and "state" in mine else state / "roles" / role


def key(bound: Mapping[str, Any], role: str, party: str) -> str | None:
    mine = bound["party"].get(party, {})
    return (mine.get("subparties", {}).get(role, mine) if role != party else mine).get("key")


def device(bound: Mapping[str, Any], role: str, party: str) -> Mapping[str, Any]:
    """A subparty inherits both device and data unless it supplies its own device."""
    mine = bound["party"].get(party, {})
    own = mine.get("subparties", {}).get(role, {}) if role != party else {}
    return own if "device" in own else mine


def unbound(roles: Mapping[str, Mapping[str, Any]], bound: Mapping[str, Any], chosen: Sequence[str]) -> list[str]:
    """All roles need keys when some run elsewhere, so each machine can state the same configuration."""
    out = [] if "params" in bound else ["params"]
    out += [f"{p}.device" for p in chosen if "device" not in bound["party"].get(p, {})]
    out += [f"{r}.address" for r, x in roles.items() if x["address"] is None]
    if any(x["party"] not in chosen for x in roles.values()):
        out += [f"{r}.key" for r, x in roles.items() if key(bound, r, x["party"]) is None]
    return out


def unmet(cfg: Mapping[str, Any], machines: Sequence[str]) -> list[str]:
    """Each auditor's party that flips coins on a developer's party's host: `Faithful` and `Secret` unmet."""
    at = placed(cfg)
    host = set(machines)
    developer = [p["name"] for p in cfg["party"] if p["principal"] == "developer"]
    out = []
    for p in (p["name"] for p in cfg["party"] if p["principal"] == K.AUDITOR):
        mine = host if at[p] in host else {at[p]}
        if shared := [q for q in developer if at[q] in mine]:
            out.append(f"{p} shares {at[p] if len(mine) == 1 else 'this host'} with the developer's "
                       f"{', '.join(shared)}: Faithful and Secret unmet")
    return out
