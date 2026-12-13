"""`verity run` and `verity config`: a configuration's parties, run on this host, and the file itself
(`verity.build`).

    verity run CONFIG [--here] [--party ROLE ...] [--on MACHINE ...] [--periods N] [--state DIR] [--bindings FILE] [--dry-run]
    verity config new --workload W --protocols P,... [--on MACHINE] [--out FILE]
    verity config new --list ID [--on MACHINE] [--out FILE]
    verity config check CONFIG
    verity config hash CONFIG

`verity run` reads CONFIG, a configuration's path (remote's and onsite's are in `benchmarks/runs/`; a list's, the
last section). It checks the
configuration, refusing any set of subprotocols that is no composite's (``composite``, `verity.build.COMPOSITES`:
onsite and remote, whose work is Pearl+'s run verdict, the only two protocol soundness covers; H1's development
composite is refused), then runs
the parties it places on the machines this host stands for (``--on``, once for each, default ``local``, and under
``--here`` every machine the configuration places a party on), or only the ``--party`` ones, for ``--periods`` periods (default 1), in the shared state
``--state`` (default a new directory under the system's temporary one). The parties are those of the static table
`REGISTRY` names: the served window's (`tools/verity/cli/verity_cli/served_table.py`);
`verity_cli`'s tests also run the toy's (`tests/tools/verity/cli/step0.py`). With no table, `verity run` and
`verity config` are refused by name (``no-table``), but on a list's configuration, which reads no table.

``--bindings FILE`` gives the bindings: the hosts, addresses and gate commands the table's pieces reach the
parties by, which the configuration never states, so binding another host changes no hash. It is TOML, a table per
party and in it a table per listed subprotocol that declares that party, and for the workload's party one for the
workload, of strings and integers (``[memory-challenger.pous] address = "HOST:PORT"``); one naming another party or subprotocol is refused by name
(``binding``). They are kept beside the run (``STATE/bindings.json``), never in its record.

``--dry-run`` runs nothing: it prints a ``PLAN`` line for each party it would run (without ``--on``, the ``--party``
ones wherever they are placed, else every party of the configuration), its machine and each entry (a table's entry
describes itself: its subprotocol, its scripts, the variables it sets, the bindings it lacks), a ``CHANNEL`` line for
each channel, and a ``DRY`` line of the counts and every unbound binding. A listed subprotocol with no entry for a party
it declares is refused ``no-party``, an entry whose script isn't in the tree ``no-piece``, and, with ``--bindings``, a
binding an entry needs that the file lacks ``unbound``.

Before the first period, where Flock's Lean verifier isn't built (`verity verify proof`'s executable), it is:
`tools/verity/lean/setup.sh`, then `lake build` in its package. Before any party starts, each party here gets a key
made for the run, an LMS key (`RUN_KEY`): its seed in ``STATE/parties/<party>/key.json``, never sent, and its public
half and that half's SHA-512 in ``STATE/public/<party>/key.json``. When a party runs in a process of its own, the run
also gets an archive of the commit that runs, ``STATE/tree.tar`` (its files under ``<commit>/``), which `run.json` names
(``tree``) beside the commit (``program``) and each party's process reads as ``VERITY_PROGRAM`` and ``VERITY_TREE``.

A party the table starts first (its ``STARTS``, `Start`: the bindings it writes, by subprotocol, its ``serve`` and
``stop``, the seconds `verity run` waits, ``within``, and the ``(subprotocol, key)`` of those a party run elsewhere
needn't give, ``optional``) starts before every other party here, in a process of its own (``start CONFIG STATE PARTY
MACHINE...``), its output in ``STATE/logs/<party>.log``; with ``--bindings`` giving every binding it writes but the
optional ones it isn't started, since it runs where they say, and giving only some of those is refused (``binding``).
`verity run` waits for what it writes, ``STATE/public/<party>/bindings.json`` (written whole, by a rename: a table per
subprotocol of strings and integers), and adds it to the run's bindings before any party that reads them starts; one
that ends first, writes other keys or writes none within ``within`` seconds is refused by name (``bindings``), and the
run stops. What it gives the verifier and the record goes under ``STATE/public/<party>/``, its own state under
``STATE/parties/<party>/``. It lives until the run ends: then, after a failure too, `verity run` stops it (SIGTERM to
its process, whose handler calls ``stop``), and prints its ``PARTY`` line with its exit code; the files it wrote are its
transcript. ``--dry-run`` prints what each one writes (``writes``) and counts none of it unbound.

A party that is an entry of the table, a function of the
configuration, the state and whether every party is on this host, runs next, each in a process of its own, one after
another in the table's order, its output in ``STATE/logs/<party>.log``; one that fails stops the run. Then the table's live parties here
(SPOT's, the core parties) run together in one live run of the deployment layer (the table's ``live``): in
this process when all of them are here, else meeting the rest over TCP at each party's ``address`` in the
configuration. Each prints a ``PARTY`` line as it finishes, with its exit code or the name it was refused by. A live run
that states its period's line (its ``period``) has it printed as the run's last line, ``PERIOD``.

When the verifier runs here, each period's verdict is its own: the composite of the listed subprotocols (remote or
onsite, its id the line's ``product``), printed as a line and written to ``STATE/record/verdicts.jsonl``:

    VERDICT {"block": I, "coins": C, "coins_on": {NAME: MACHINE},
             "components": {NAME: accept|reject|undecided|development|error|absent}, "configuration": HASH, "product": ID,
             "program": COMMIT, "reason": R, "registration": DIGEST, "run": RUN, "simulated": [...], "verdict": V}

``configuration`` is the file's hash and ``program`` the commit that ran, the running tree's (`run.json` holds both).
``coins_on`` gives each listed subprotocol with a channel that carries coins the machine its coins were flipped on: its
sender's, or the workload's when this host stands for both, unless the table's line names that machine itself (onsite's
memory attesters, whose bindings say where they ran).

onsite's ``block`` is its execution phase's seal digest, the one the served window publishes (`served_table.PHASE`).
onsite's line reads a record the workload's node composed, its verdicts as the record has them; ``answer_from`` names
each row's stated source and decides nothing. Under ``VERITY_HOLD_PLACEMENT=1`` its accepts, each row's and the combined
one, read ``undecided`` (`served_table.AS_WRITTEN` in the reason).
remote's line read from a record the prover composed, the serving node's own or a deferral's follow-on's, not a compose
gate's answer, has ``source`` (``serving-node``, ``follow-on``), its reason led by a sentence saying so, and
``development`` where the record says accept, a row's or the line's (`served_table.DEVELOPMENT_VERDICT`): no accept of it counts.
onsite's line also has ``trusted-device``: each memory attester's premise that its device ran on a machine the
developer doesn't control (`memory_attester.trusted_device`), by component, from the outcome of its run here, and the
network attester's, from its piece's placement (where it ran, its key and its ``coins_on``).
onsite's has ``coins_on``: the machine each memory attester's key and coins were made on, the attester's where its
binding is given, else the workload's, a development run's, which makes ``coins`` ``simulated``.
remote's has ``coins_on``, over the placement's: the machine each component whose challenger gate is optional had its
coins flipped on, the challenger's where its gate is bound, else the workload's, which makes ``coins`` ``simulated``;
onsite's has Pearl+'s by the same rule.
remote's has ``answer_from`` only for a component whose declaration says what of its run no auditor-side entry checks
(`Scheme.unchecked`), which ends that row's ``answer_from`` on onsite's line too, whatever the verdict.

``coins`` is ``simulated`` when the challenger's host is one a prover's party is on (its machine, or two machines this
host stands for), else ``development`` (the keys are made for the run). ``simulated`` names each premise the placement
leaves unmet (a party that sends coins on a developer's party's host: `Faithful` and `Secret`), and a configured program
commit that isn't the running tree's, except under ``--here``, which runs the running tree's commit as the program.

The transcripts: an entry's messages are the files it wrote into the state, one line a file
(``STATE/transcripts/<party>.jsonl``: its path, bytes, SHA-512 and kind, ``public`` under ``record/`` and ``public/``,
else ``private``), and the record keeps the public lines (``record/transcripts/``); the live parties' are the
deployment layer's, under ``STATE/runs/``.

The exit code is 0 when every period's verdict accepts and no party was refused, 1 when one rejects, 2 otherwise (a
party that failed or was refused, and the verifier gave no verdict). `verity config check` prints ``ok HASH`` or
``refused NAME: DETAIL`` (exit 2), and `verity config new` writes a configuration that states only its choices, its
program the running tree's commit; with ``--list ID``, a list's.

A list's configuration (`verity/config/v1`, `verity.build.check_list`) runs the list's spec on the loop instead, the
path picked by the format alone; so does one that names a spec `product spec` hosts that is no list (registration,
PoUS's setup and Pearl+'s run before an epoch is served). Its parties are the spec's (`list_parties`, asked of `product spec`, `LIST_HOST`,
built where it isn't), and ``--bindings FILE`` is TOML of these, each path from the file's directory:

    params = "PATH"                              the run's parameters: {"params": [each entry's]}, each entry's with
                                                 its keys in the configuration (``[params."ID"]``) added, none of which
                                                 it restates (else refused ``restated``); no statement, which the
                                                 prover says in the run (else refused ``statement``). Where the spec
                                                 is no list: {"params": its own}, with the configuration's ``[params]``
    path = ["DIR", ...]                          directories on each party's process's sys.path
    [party.P]  device, data, key, state          device: module:attr, called (role, data) for what P's device gives
                                                 it (`verity.runtime.process`'s capabilities and device); key: its file;
                                                 state: P's state directory (else STATE/roles/P), where its device
                                                 keeps what it keeps from one run to the next, whatever the configuration
    [party.P.subparties.S]  address, runs, key,  a subparty of P: where it listens, the runs it is P in, its key, and
                            device, data         a device of its own, read as P's is, in place of P's

A key file is of the form `run_keys` writes (`RunKey`). Where every role runs here, `verity run` makes each role's
(``STATE/parties/<role>/key.json``); where one runs elsewhere, every role's comes from the bindings (a public half,
``public_key``, for a role elsewhere), so that every machine states one configuration to the handshake. ``--dry-run``
prints a ``PLAN`` line for each party (its machine, address, device and subparties) and a ``DRY`` line with what is
unbound (the parameters, a party's device, a role's address or key), refused ``unbound`` under ``--bindings``, as a run
is before any party starts. A run starts every role of the parties placed here at once, each in a process of its own
(``python -m verity.runtime.process STATE/processes/<role>.json``, its summary in ``STATE/logs/<role>.out``, the rest
in ``.log``), each handed a socket listening at its address that `verity run` binds (``listen_fd``), so that an
address may be port 0 where every role runs here (else refused ``address``); it waits for each and prints its
``PARTY`` line, and where the verifier runs here the ``VERDICT`` line from the verifier's outcome in its run's summary:
``product`` the spec's id, ``components`` each entry's verdict by the entry's id (the spec's, as `product spec`
answers a list's ``entries``; none where the spec is no list) from the verifier's record, ``coins`` ``simulated`` where an auditor's party shares a host
with a developer's (each named in ``simulated``), else ``development``, and ``block`` and ``registration`` null. A
list's run is one run (else refused ``periods``). The exit code is 0 where the verifier accepts and every role here
completed, 1 where it rejects (its reason the first rejected run's in the verifier's record, after its entry's id,
or the outcome's where no entry's run is rejected; an abort ends the run rejected, its reason the outcome's or
``left: PARTY``), 2 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verity import build as K
from verity.channel import Refused
from verity.commitments.crypto import lms
from verity.runtime import loop
from verity.runtime.channels import split_address
from verity.runtime.transcript import PartyLog

from . import VERIFIER as LEAN_VERIFIER, settings, verify_proof_exe, verify_proof_path

ROOT = Path(__file__).resolve().parents[4]
#: the static table: the directory on its import path, and its module (module docstring)
REGISTRY: tuple[Path, str] | None = (Path(__file__).resolve().parent, "served_table")
#: the bindings `begin` keeps beside the run (module docstring)
BINDINGS = "bindings.json"
#: what isn't an entry's message in the state: the build, the logs, the transcripts, the run, its bindings and the tools
UNSENT = ("build", "logs", "transcripts", "run.json", BINDINGS, "tools.json", "record/transcripts",
          "record/verdicts.jsonl", "parties", "tree.tar")
PUBLIC = ("record/", "public/")
VERIFIER = "verifier"
RUN_KEY = lms.Params(64, 1, 4)
STOP_SECONDS = 60
Entry = Callable[[Mapping[str, Any], Path, bool], int]


@dataclass(frozen=True)
class Start:
    writes: Mapping[str, tuple[str, ...]]
    serve: Callable[[Mapping[str, Any], Path], None]
    stop: Callable[[Mapping[str, Any], Path], None]
    within: int = 600
    optional: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class Registry:
    """What `verity run` reads off step 0's table: each subprotocol's declaration and parties, each workload's
    declaration and party (an entry, or the table's mark of a live party), the order a machine's entries run in, and
    the live run (``live(config, state, here) -> RunResult``)."""

    components: Mapping[str, K.Component]
    workloads: Mapping[str, K.Workload]
    workers: Mapping[str, Entry | str]
    parties: Mapping[str, Mapping[str, Entry | str]]
    order: Sequence[str]
    live: Callable[[Mapping[str, Any], Path, Sequence[str]], Any]
    starts: Mapping[str, Start] = field(default_factory=dict)

    def entries(self, cfg: Mapping[str, Any], party: str) -> list[tuple[str, Entry | str]]:
        """``party``'s entries under ``cfg``: the workload's when it is the workload's party, then each listed
        subprotocol's that declares it, a subprotocol's after those it requires; refused by name where a subprotocol has
        none yet."""
        w = cfg["workload"]["name"]
        out: list[tuple[str, Entry | str]] = []
        if any(r.name == party for r in self.workloads[w].parties):
            out.append((w, self.workers[w]))
        for c in _required_first(cfg["protocols"], self.components):
            if any(r.name == party for r in self.components[c].parties):
                if party not in self.parties.get(c, {}):
                    raise Refused("no-party", f"{c} has no step-0 {party} yet: verity run runs "
                                              f"{', '.join(sorted(self.parties))}")
                out.append((c, self.parties[c][party]))
        return out

    def functions(self, cfg: Mapping[str, Any], party: str) -> list[Entry]:
        """``party``'s entries that run in a process of their own."""
        return [e for _, e in self.entries(cfg, party) if callable(e)]

    def is_live(self, cfg: Mapping[str, Any], party: str) -> bool:
        return any(not callable(e) for _, e in self.entries(cfg, party))


def _required_first(names: Sequence[str], components: Mapping[str, K.Component]) -> list[str]:
    out: list[str] = []

    def visit(n: str) -> None:
        if n not in out:
            for r in components[n].requires:
                visit(r)
            out.append(n)
    for n in names:
        visit(n)
    return out


def registry(table: tuple[Path, str] | None = None) -> Registry:
    """Step 0's table: ``table``, else `REGISTRY`; refused by name (``no-table``) when there is neither."""
    table = table or REGISTRY
    if table is None:
        raise Refused("no-table", "step 0 has no table: the toy it ran was removed, and no workload's protocols "
                                  "have brought theirs yet")
    path, module = table
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    D = importlib.import_module(module)
    return Registry(D.MANIFESTS, {n: w for n, (w, _) in D.WORKLOADS.items()},
                    {n: e for n, (_, e) in D.WORKLOADS.items()}, D.PIECES, D.ORDER, D.live, getattr(D, "STARTS", {}))


def load(path: Path, reg: Registry | None = None) -> dict[str, Any]:
    """The configuration at ``path``, checked (`Refused` by name): a list's (`verity/config/v1`) against its spec's
    parties (`list_parties`), any other against the declarations of the table ``reg``, else `registry`'s."""
    cfg = K.parse(path.read_text())
    if K.format_of(cfg) == K.LIST_FORMAT:
        return K.check_list(cfg, list_parties, list_entries)
    reg = reg or registry()
    return K.check(cfg, reg.components, reg.workloads)


# --- placement ---------------------------------------------------------------------------------------------------------

def placed(cfg: Mapping[str, Any]) -> dict[str, str]:
    return {p["name"]: p["machine"] for p in cfg["party"]}


def plan(cfg: Mapping[str, Any], reg: Registry, machines: Sequence[str], wanted: Sequence[str] = ()) -> list[str]:
    """The parties this run runs, the entries first in the table's order: ``wanted``, each placed on one of
    ``machines``, else every party the configuration places on them; each with its entries (`Registry.entries`)."""
    at, chosen = placed(cfg), list_plan(cfg, machines, wanted)
    for p in chosen:
        reg.entries(cfg, p)
    rank = {p: i for i, p in enumerate(reg.order)}
    return sorted(chosen, key=lambda p: (rank.get(p, len(rank)), list(at).index(p)))


def bindings(path: Path | None, cfg: Mapping[str, Any], reg: Registry) -> dict[str, dict[str, dict[str, Any]]]:
    """The bindings at ``path`` (module docstring), checked against ``cfg``; refused by name (``toml``,
    ``binding``)."""
    if path is None:
        return {}
    got = K.parse(path.read_text())
    parties = {p["name"] for p in cfg["party"]}
    for party, tables in got.items():
        if party not in parties:
            raise Refused("binding", f"{path} binds {party}, which the configuration has no party of (its parties: "
                                     f"{', '.join(sorted(parties))})")
        w = cfg["workload"]["name"]
        mine = [w] * any(r.name == party for r in reg.workloads[w].parties) + \
            [c for c in cfg["protocols"] if any(r.name == party for r in reg.components[c].parties)]
        if not isinstance(tables, Mapping) or not all(isinstance(t, Mapping) for t in tables.values()):
            raise Refused("binding", f"{path}: [{party}] holds a table per component ([{party}.COMPONENT])")
        if extra := sorted(set(tables) - set(mine)):
            raise Refused("binding", f"{path} binds {party} for {', '.join(extra)}, not a listed component that "
                                     f"declares it ({', '.join(mine) or 'none'})")
        for c, t in tables.items():
            if bad := sorted(k for k, v in t.items() if type(v) not in (str, int)):
                raise Refused("binding", f"{path}: {party}.{c}'s {', '.join(bad)} are strings or integers")
    return {p: {c: dict(t) for c, t in tables.items()} for p, tables in got.items()}


def describe(cfg: Mapping[str, Any], component: str, entry: Entry | str, bound: Mapping[str, Any]) -> dict[str, Any]:
    """An entry as the dry run prints it: its own ``describe(cfg, bindings)`` when it has one."""
    if hasattr(entry, "describe"):
        return {"component": component, **entry.describe(cfg, bound)}
    return {"component": component, "entry": "live" if not callable(entry) else getattr(entry, "__name__", "entry")}


def dry(cfg: Mapping[str, Any], reg: Registry, chosen: Sequence[str], bound: Mapping[str, Any]) -> list[str]:
    """The dry run (module docstring): every party of ``chosen`` resolved with its entries, every channel; the
    bindings still unbound. Refused by name (``no-piece``) where an entry's script is missing."""
    at, principal = placed(cfg), {p["name"]: p["principal"] for p in cfg["party"]}
    plans = [{"party": p, "machine": at[p], "principal": principal[p],
              "entries": [describe(cfg, c, e, bound) for c, e in reg.entries(cfg, p)],
              **({"writes": {c: list(k) for c, k in reg.starts[p].writes.items()}} if p in reg.starts else {})}
             for p in chosen]
    if missing := sorted({f"{x['party']}'s {e['component']} piece: {s}" for x in plans for e in x["entries"]
                          for s in e.get("missing", ())}):
        raise Refused("no-piece", f"not in the tree: {'; '.join(missing)}")
    for x in plans:
        say("PLAN", x)
    for c in cfg["channel"]:
        say("CHANNEL", {"from": c["from"], "to": c["to"], "messages": c["messages"], "after": c["after"]})
    written = {f"{p}.{c}.{k}" for p in starting(reg, chosen, bound) for c, ks in reg.starts[p].writes.items()
               for k in ks}
    unbound = sorted({u for x in plans for e in x["entries"] for u in e.get("unbound", ())} - written)
    say("DRY", {"configuration": K.digest(cfg), "parties": len(plans), "channels": len(cfg["channel"]),
                "entries": sum(len(x["entries"]) for x in plans), "unbound": unbound})
    return unbound


def starting(reg: Registry, chosen: Sequence[str], bound: Mapping[str, Any]) -> list[str]:
    out = []
    for p in (p for p in chosen if p in reg.starts):
        keys = [(c, k) for c, ks in reg.starts[p].writes.items() for k in ks if (c, k) not in reg.starts[p].optional]
        given = [f"{p}.{c}.{k}" for c, k in keys if k in bound.get(p, {}).get(c, {})]
        if given and len(given) < len(keys):
            raise Refused("binding", f"--bindings gives {', '.join(given)} of what {p} writes, not all of it: give "
                                     f"every one ({p} runs where they say) or none ({p} starts here)")
        if not given:
            out.append(p)
    return out


def run_keys(state: Path, parties: Iterable[str]) -> None:
    for p in parties:
        mine, public = state / "parties" / p / "key.json", state / "public" / p / "key.json"
        if mine.is_file():
            continue
        seed = os.urandom(64)
        half = lms.public_key(lms.keygen(RUN_KEY, seed))
        params = {"params": [RUN_KEY.N, RUN_KEY.W, RUN_KEY.H]}
        for f in (mine, public):
            f.parent.mkdir(parents=True, exist_ok=True)
        mine.touch(mode=0o600)
        mine.write_text(json.dumps({**params, "seed": seed.hex()}, sort_keys=True))
        public.write_text(json.dumps({**params, "public_key": half.hex(), "sha512": hashlib.sha512(half).hexdigest()},
                                     sort_keys=True))


def archive(state: Path, commit: str, root: Path = ROOT) -> str:
    out, part = state / "tree.tar", state / "build" / "tree.tar"
    if not out.is_file():
        part.parent.mkdir(parents=True, exist_ok=True)
        with open(part, "wb") as f:
            rc = subprocess.run(["git", "archive", "--format=tar", f"--prefix={commit}/", commit], cwd=root,
                                stdout=f).returncode
        if rc:
            raise Refused("tree", f"`git archive {commit}` exited {rc} in {root}: no party gets the run's tree")
        part.replace(out)
    return out.name


def sharing(cfg: Mapping[str, Any], reg: Registry, machines: Sequence[str]) -> dict[str, list[str]]:
    listed = [reg.components[c] for c in cfg["protocols"]]
    parties, channels = K.declared(listed, reg.workloads[cfg["workload"]["name"]])
    at, out = placed(cfg), {}
    for p in sorted({ch.sender for ch in channels.values() if ch.carries_coins}):
        host = set(machines) if at[p] in machines else {at[p]}
        if shared := sorted(q for q, m in at.items() if m in host and parties[q].principal == "developer"):
            out[p] = shared
    return out


def unmet(cfg: Mapping[str, Any], reg: Registry, head: str | None, machines: Sequence[str] = (K.LOCAL,)) -> list[str]:
    """The premises the run's placement leaves unmet (module docstring): each party that sends coins on a developer's
    party's host (its machine, or ``machines``, the ones this host stands for), and a configured program commit other
    than the running tree's ``head``."""
    at, host = placed(cfg), f"this host ({', '.join(machines)})"
    out = [f"{p} shares {at[p] if {at[q] for q in shared} == {at[p]} else host} with the developer's "
           f"{', '.join(shared)}: Faithful and Secret unmet" for p, shared in sharing(cfg, reg, machines).items()]
    if head != cfg["program"]["commit"]:
        out.append(f"the program is the running tree's {head}, not the configured {cfg['program']['commit']}")
    return out


def coins_on(cfg: Mapping[str, Any], reg: Registry, machines: Sequence[str]) -> dict[str, str]:
    at = placed(cfg)
    work = at[reg.workloads[cfg["workload"]["name"]].parties[0].name]
    return {c: work if at[ch.sender] in machines and work in machines else at[ch.sender]
            for c in cfg["protocols"] for ch in reg.components[c].channels if ch.carries_coins}


# --- the state ---------------------------------------------------------------------------------------------------------

def _unsent(rel: str) -> bool:
    return any(rel == u or rel.startswith(u + "/") for u in UNSENT)


def files(state: Path) -> dict[str, tuple[int, int]]:
    """Every regular file in ``state`` but `UNSENT`'s: its size and modification time, by path."""
    out = {}
    for d, _, names in os.walk(state):
        for n in names:
            f = Path(d) / n
            rel = f.relative_to(state).as_posix()
            if f.is_symlink() or not f.is_file() or _unsent(rel):
                continue
            st = f.stat()
            out[rel] = (st.st_size, st.st_mtime_ns)
    return out


def _sha512(path: Path) -> str:
    h = hashlib.sha512()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def transcribe(state: Path, party: str, written: Iterable[str]) -> None:
    """``party``'s transcript lines for the files it ``written`` (module docstring), appended; the public ones to the
    record's copy too."""
    lines = []
    for rel in sorted(written):
        f = state / rel
        if f.is_file():
            lines.append({"file": rel, "bytes": f.stat().st_size, "sha512": _sha512(f),
                          "kind": "public" if rel.startswith(PUBLIC) else "private"})
    for d, keep in ((state / "transcripts", lines), (state / "record" / "transcripts",
                                                     [x for x in lines if x["kind"] == "public"])):
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{party}.jsonl", "a") as f:
            f.writelines(json.dumps(x, sort_keys=True) + "\n" for x in keep)


def changed(before: Mapping[str, tuple[int, int]], after: Mapping[str, tuple[int, int]]) -> list[str]:
    return [f for f, v in after.items() if before.get(f) != v]


def head() -> str | None:
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def build_verifier(root: Path = ROOT, run: Callable[..., Any] = subprocess.run) -> None:
    exe = verify_proof_path(root)
    if exe.is_file():
        return
    print(f"verity run: {exe.relative_to(root)} is not built: building the verifier (setup.sh, then lake build)",
          file=sys.stderr, flush=True)

    def step(argv: list[str], cwd: Path) -> None:
        if rc := run(argv, cwd=cwd).returncode:
            raise Refused("verifier", f"`{' '.join(argv)}` exited {rc} in {cwd}: the verifier isn't built")

    step(["bash", "tools/verity/lean/setup.sh", LEAN_VERIFIER], root)
    step([shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake"), "build", verify_proof_exe(root)],
         root / LEAN_VERIFIER)
    if not exe.is_file():
        raise Refused("verifier", f"lake build wrote no {exe.relative_to(root)}")


def begin(cfg: Mapping[str, Any], state: Path, periods: int, machines: Sequence[str], hooks: Iterable[str],
          bound: Mapping[str, Any] | None = None, program: str | None = None, tree: bool = False) -> dict[str, Any]:
    """The run's ``run.json`` (module docstring), written before any party starts, or the one in ``state`` when it is
    this configuration's run at ``periods`` (another machine's parties); the bindings ``bound`` beside it."""
    state.mkdir(parents=True, exist_ok=True)
    if bound:
        (state / BINDINGS).write_text(json.dumps(bound, indent=1, sort_keys=True))
    digest = K.digest(cfg)
    f = state / "run.json"
    if f.exists():
        run = json.loads(f.read_text())
        if run["configuration"] != digest or run["periods"] != periods:
            raise Refused("state", f"{state} holds the run of configuration {run['configuration'][:16]}… at "
                                   f"{run['periods']} periods, not {digest[:16]}… at {periods}")
        return run
    run = {"run": settings.run_id(), "periods": periods, "configuration": digest,
           "hooks": sorted(hooks), "parties": placed(cfg), "machines": list(machines), "program": program,
           "tree": archive(state, program) if tree and program else None}
    state.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(run, indent=1, sort_keys=True))
    (state / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True))
    return run


# --- running the parties -----------------------------------------------------------------------------------------------

def run_party(cfg: Mapping[str, Any], reg: Registry, state: Path, party: str, local: bool) -> int:
    """``party``'s entries here, one after another; the first that fails stops it."""
    for entry in reg.functions(cfg, party):
        if rc := entry(cfg, state, local):
            return rc
    return 0


class Processes:
    """Each entry in a process of its own (``python -m verity_cli.run party CONFIG STATE PARTY MACHINE...``, the
    machines this host stands for), its output in ``STATE/logs/<party>.log``."""

    def __init__(self, config: Path, state: Path, machines: Sequence[str]) -> None:
        self.config, self.state, self.machines = config.resolve(), state, list(machines)
        self.argv = [sys.executable, "-m", "verity_cli.run"]

    def _env(self) -> dict[str, str]:
        run = json.loads((self.state / "run.json").read_text())
        return {**os.environ, "VERITY_PROGRAM": run.get("program") or "",
                "VERITY_TREE": str(self.state / run["tree"]) if run.get("tree") else ""}

    def _argv(self, verb: str, party: str) -> list[str]:
        (self.state / "logs").mkdir(parents=True, exist_ok=True)
        return [*self.argv, verb, str(self.config), str(self.state), party, *self.machines]

    def run(self, party: str) -> int:
        argv = self._argv("party", party)
        with open(self.state / "logs" / f"{party}.log", "w") as log:
            return subprocess.run(argv, cwd=ROOT, env=self._env(), stdout=log, stderr=subprocess.STDOUT).returncode

    def start(self, party: str) -> Spawned:
        argv = self._argv("start", party)
        with open(self.state / "logs" / f"{party}.log", "w") as log:
            return Spawned(subprocess.Popen(argv, cwd=ROOT, env=self._env(), stdout=log, stderr=subprocess.STDOUT))


@dataclass(frozen=True)
class Spawned:
    process: subprocess.Popen

    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self) -> int:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                return self.process.wait(STOP_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
        return self.process.wait()


@dataclass(frozen=True)
class Served:
    start: Start
    cfg: Mapping[str, Any]
    state: Path

    def alive(self) -> bool:
        return True

    def stop(self) -> int:
        self.start.stop(self.cfg, self.state)
        return 0


class InProcess:
    """Each entry in this process: for a run whose entries are functions of the test that runs it."""

    def __init__(self, cfg: Mapping[str, Any], reg: Registry, state: Path, local: bool) -> None:
        self.cfg, self.reg, self.state, self.local = cfg, reg, state, local

    def run(self, party: str) -> int:
        return run_party(self.cfg, self.reg, self.state, party, self.local)

    def start(self, party: str) -> Served:
        self.reg.starts[party].serve(self.cfg, self.state)
        return Served(self.reg.starts[party], self.cfg, self.state)


def say(what: str, body: Mapping[str, Any]) -> None:
    print(f"{what} " + json.dumps(body, sort_keys=True), flush=True)


def _failed(state: Path, party: str, e: Exception) -> None:
    (state / "logs").mkdir(parents=True, exist_ok=True)
    (state / "logs" / f"{party}.error").write_text(f"{type(e).__name__}: {e}")


def wait_bindings(state: Path, party: str, start: Start, alive: Callable[[], bool],
                  clock: Callable[[], float] | None = None, pause: Callable[[float], Any] | None = None
                  ) -> dict[str, dict[str, Any]]:
    clock, pause = clock or time.monotonic, pause or time.sleep
    f, until = state / "public" / party / "bindings.json", clock() + start.within
    if not f.is_file():
        print(f"verity run: waiting up to {start.within} s for {party}'s bindings (it builds its verifier and keys first)",
              file=sys.stderr, flush=True)
    while not f.is_file():
        if not alive():
            raise Refused("bindings", f"{party} ended before it wrote {f} (its log: STATE/logs/{party}.log)")
        if clock() >= until:
            raise Refused("bindings", f"{party} wrote no {f} within {start.within} s, so no party that reads it "
                                      f"starts (its log: STATE/logs/{party}.log)")
        pause(0.1)
    try:
        got = json.loads(f.read_text())
    except ValueError as e:
        raise Refused("bindings", f"{party}'s {f} isn't JSON ({e}): write it whole, by a rename") from None
    want = {c: sorted(ks) for c, ks in start.writes.items()}
    if not isinstance(got, dict) or not all(isinstance(t, dict) for t in got.values()) \
            or {c: sorted(t) for c, t in got.items()} != want \
            or any(type(v) not in (str, int) for t in got.values() for v in t.values()):
        raise Refused("bindings", f"{party} wrote {json.dumps(got, sort_keys=True)[:400]} in {f}, not a table per "
                                  f"subprotocol of strings and integers keyed {json.dumps(want, sort_keys=True)}")
    return got


def bind(state: Path, party: str, written: Mapping[str, Mapping[str, Any]]) -> None:
    f = state / BINDINGS
    bound = json.loads(f.read_text()) if f.is_file() else {}
    for c, t in written.items():
        bound.setdefault(party, {}).setdefault(c, {}).update(t)
    f.write_text(json.dumps(bound, indent=1, sort_keys=True))


def execute(cfg: Mapping[str, Any], reg: Registry, state: Path, chosen: Sequence[str], runner: Any,
            premises: Sequence[str], machines: Sequence[str] = (K.LOCAL,), starts: Sequence[str] = ()) -> int:
    """``chosen``'s parties run in ``state`` by ``runner`` (`Processes` or `InProcess`): those it ``starts`` first,
    each waited on for its bindings, then the entries, each one's transcript written, then its live parties' run, then
    the verdicts when the verifier is among them, and last each started party stopped (module docstring); the exit
    code."""
    started: list[tuple[str, Any, dict[str, tuple[int, int]]]] = []
    period: list[Mapping[str, Any]] = []
    rc = 2
    try:
        for p in starts:
            before = files(state)
            try:
                started.append((p, runner.start(p), before))
                written = wait_bindings(state, p, reg.starts[p], started[-1][1].alive)
            except Refused as e:
                print(f"verity run: refused {e.name}: {e.detail}", file=sys.stderr)
                return 2
            except Exception as e:  # noqa: BLE001  (a party that can't start failed, and the run stops)
                _failed(state, p, e)
                print(f"verity run: {p} didn't start: {type(e).__name__}: {e}", file=sys.stderr)
                return 2
            bind(state, p, written)
            say("STARTED", {"party": p, "writes": {c: sorted(t) for c, t in written.items()}})
        rc = _parties(cfg, reg, state, [p for p in chosen if p not in starts], runner, premises, machines, period)
    finally:
        for p, h, before in reversed(started):
            try:
                stopped = h.stop()
            except Exception as e:  # noqa: BLE001  (a stop that raises failed)
                _failed(state, p, e)
                stopped = 1
            transcribe(state, p, [f for f in changed(before, files(state)) if f.startswith(f"public/{p}/")])
            say("PARTY", {"party": p, "exit": stopped})
            rc = rc or (2 if stopped else 0)
        for x in period:
            say("PERIOD", x)
    return rc


def _parties(cfg: Mapping[str, Any], reg: Registry, state: Path, chosen: Sequence[str], runner: Any,
             premises: Sequence[str], machines: Sequence[str], period: list[Mapping[str, Any]]) -> int:
    """The entries, then the live run, whose period's line, where it states one, goes into ``period``; the exit code."""
    run = json.loads((state / "run.json").read_text())
    for p in (p for p in chosen if reg.functions(cfg, p)):
        before = files(state)
        try:
            rc = runner.run(p)
        except Exception as e:  # noqa: BLE001  (an entry that raises failed, and the run stops)
            _failed(state, p, e)
            rc = 1
        transcribe(state, p, changed(before, files(state)))
        say("PARTY", {"party": p, "exit": rc})
        if rc:
            return 2
    here = [p for p in chosen if reg.is_live(cfg, p)]
    if not here:
        return 0
    try:
        r = reg.live(cfg, state, here)
    except Refused as e:
        print(f"verity run: refused {e.name}: {e.detail}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"verity run: refused live: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if (said := getattr(r, "period", None)) is not None:
        period.append(said)
    for p, o in sorted(r.outcomes.items()):
        say("PARTY", {"party": p, "refused": o["refused"]})
        if o["refused"] is not None:
            print(f"{p}: refused {o['refused']}: {json.dumps(o['outcome'], sort_keys=True, default=str)[:2000]}",
                  file=sys.stderr)
    refused = any(o["refused"] is not None for o in r.outcomes.values())
    if VERIFIER not in here:
        return 2 if refused else 0
    lines = [{**x, "run": run["run"], "configuration": run["configuration"], "program": run.get("program"),
              "simulated": list(premises)}
             for x in (r.outcomes[VERIFIER]["outcome"] or {}).get("verdicts", [])]
    on = coins_on(cfg, reg, machines)
    lines = [{**x, "coins_on": {**on, **x.get("coins_on", {})}} for x in lines]
    if sharing(cfg, reg, machines):
        lines = [{**x, "coins": "simulated"} for x in lines]
    for line in lines:
        say("VERDICT", line)
    (state / "record").mkdir(parents=True, exist_ok=True)
    (state / "record" / "verdicts.jsonl").write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines))
    verdicts = {x["verdict"] for x in lines}
    if "reject" in verdicts:
        return 1
    return 0 if verdicts == {"accept"} and len(lines) == run["periods"] and not refused else 2


def hooks_of(cfg: Mapping[str, Any], reg: Registry) -> set[str]:
    return set().union(*(reg.components[c].needs for c in cfg["protocols"]))


def run_main(argv: Sequence[str], reg: Registry | None = None, in_process: bool = False) -> int:
    ap = argparse.ArgumentParser(prog="verity run", description="Run a configuration's parties on this "
                                 "host (module docstring of verity_cli.run).")
    ap.add_argument("config", metavar="CONFIG", help="a configuration's path")
    ap.add_argument("--here", action="store_true", help="this host stands for every machine the configuration places a "
                    "party on, and the program is the running tree's commit")
    ap.add_argument("--party", action="append", default=[], metavar="ROLE", help="only this party (repeatable)")
    ap.add_argument("--on", dest="machines", action="append", default=[], metavar="MACHINE", help="a machine's name "
                    f"in the configuration that this host stands for (repeatable; default {K.LOCAL}, or under --here "
                    "every machine the configuration places a party on)")
    ap.add_argument("--periods", type=int, default=1, metavar="N", help="the run's periods (default 1)")
    ap.add_argument("--state", metavar="DIR", help="the parties' shared state (default a new temporary directory)")
    ap.add_argument("--bindings", metavar="FILE", help="the bindings: hosts, addresses and gate commands (TOML)")
    ap.add_argument("--dry-run", action="store_true", help="resolve every party, channel and entry, and run nothing")
    a = ap.parse_args(argv)
    if a.periods < 1:
        ap.error(f"--periods is at least 1, not {a.periods}")
    try:
        config = Path(a.config)
        cfg = load(config, reg)
        if cfg["format"] == K.LIST_FORMAT:
            return list_main(a, cfg)
        reg = reg or registry()
        bound = bindings(Path(a.bindings) if a.bindings else None, cfg, reg)
        machines = list(dict.fromkeys(a.machines or (placed(cfg).values() if a.here else [K.LOCAL])))
        if a.dry_run:
            at = placed(cfg)
            if not a.machines and (unknown := [p for p in a.party if p not in at]):
                raise Refused("unknown-party", f"{', '.join(unknown)} (the configuration's: {', '.join(at)})")
            unbound = dry(cfg, reg, plan(cfg, reg, machines, a.party) if a.machines else
                          list(dict.fromkeys(a.party)) or list(at), bound)
            if a.bindings and unbound:
                raise Refused("unbound", f"{a.bindings} doesn't bind {', '.join(unbound)}")
            return 0
        state = Path(a.state or tempfile.mkdtemp(prefix="verity-run-")).resolve()
        chosen = plan(cfg, reg, machines, a.party)
        starts = starting(reg, chosen, bound)
        ran = head()
        begin(cfg, state, a.periods, machines, hooks_of(cfg, reg), bound, ran, tree=bool(starts) or not in_process)
        run_keys(state, chosen)
        build_verifier()
    except Refused as e:
        print(f"verity run: refused {e.name}: {e.detail}", file=sys.stderr)
        return 2
    say("RUN", {"state": str(state), "parties": chosen, "configuration": K.digest(cfg), "periods": a.periods})
    runner = (InProcess(cfg, reg, state, set(placed(cfg).values()) <= set(machines)) if in_process else
              Processes(config, state, machines))
    program = {**cfg, "program": {**cfg["program"], "commit": ran}} if a.here and ran else cfg
    return execute(cfg, reg, state, chosen, runner, unmet(program, reg, ran, machines), machines, starts)


def party_main(argv: Sequence[str]) -> int:
    """One party's entries in this process (`Processes`): ``party CONFIG STATE PARTY MACHINE...``."""
    config, state, party, *machines = argv
    reg = registry()
    cfg = load(Path(config), reg)
    return run_party(cfg, reg, Path(state), party, set(placed(cfg).values()) <= set(machines))


# --- a list on the loop (verity/config/v1) -----------------------------------------------------------------------------

#: the Lake package whose executable hosts the specs a configuration names (`product spec`), and the executable
LIST_HOST = ("verity/protocols/onsite/verifier/lean", "product")
#: the bindings of a list's run: the top level's keys, a party's, and a subparty's
LIST_BINDINGS = ("params", "party", "path")
LIST_PARTY = ("data", "device", "key", "state", "subparties")
LIST_SUBPARTY = ("address", "data", "device", "key", "runs")


def list_host(root: Path = ROOT, run: Callable[..., Any] = subprocess.run) -> tuple[str, str]:
    """The command that hosts the lists' specs, `lake build` first where the executable isn't built."""
    package, exe = root / LIST_HOST[0], LIST_HOST[1]
    path = package / ".lake" / "build" / "bin" / exe
    if not path.is_file():
        print(f"verity run: {path.relative_to(root)} is not built: lake build {exe}", file=sys.stderr, flush=True)
        argv = [shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake"), "build", exe]
        if rc := run(argv, cwd=package).returncode:
            raise Refused("verifier", f"`{' '.join(argv)}` exited {rc} in {package}: the lists' host isn't built")
    return str(path), "spec"


def list_protocol(config: Mapping[str, Any]) -> Any:
    """The list a run's configuration names (``protocol``), with its ``subparties``: `verity.build.build`'s
    `ProtocolDef`, as `verity.runtime.process` loads it."""
    return K.build(config, list_host(), subparties=config.get("subparties", {}))


def list_parties(id: str) -> dict[str, str]:
    """The parties of the list ``id``, each with its principal, as its spec has them; an id the host has no spec
    under is refused (``unknown-protocol``)."""
    try:
        return {r.name: r.principal for r in list_protocol({"protocol": id}).manifest.parties}
    except loop.NoAnswer as e:
        raise Refused("unknown-protocol", f"{id}: {e}") from None


def list_entries(id: str) -> tuple[str, ...]:
    """The ids of the list ``id``'s entries, in its order, as its spec has them (`loop.Hosted`'s ``entries``); none
    where the spec is no list."""
    try:
        return loop.Hosted.of(list_host(), id).entries
    except loop.NoAnswer as e:
        raise Refused("unknown-protocol", f"{id}: {e}") from None


def list_params(cfg: Mapping[str, Any], path: str) -> dict[str, Any]:
    """The run's parameters: the bindings' file at ``path`` (module docstring), each entry's parameters with its table's
    in the configuration (``[params."ENTRY-ID"]``) added; where the spec is no list, its own with the configuration's
    ``[params]`` added. Refused by name where the file's ``params`` is no list of one for each entry (``entries``),
    where an entry the configuration states keys of, or a spec that is no list, has parameters that are no object
    (``binding``), where the file states a key the configuration states (``restated``): the auditor's parameter is
    not the bindings' to restate, and where it states a statement (``statement``), which the prover says in the run."""
    got = json.loads(Path(path).read_text())
    if isinstance(got, Mapping) and "statement" in got:
        raise Refused("statement", f"{path} states a statement: the list's statement is the prover's first message in "
                                   "the run, from its input, and no parameter")
    ids, tables = list_entries(cfg["protocol"]), cfg.get("params", {})
    each = got.get("params") if isinstance(got, Mapping) else None
    if not ids:
        if not isinstance(each, Mapping):
            raise Refused("binding", f"{path}: params is the object of {cfg['protocol']}'s parameters, which is no "
                                     f"list, not {type(each).__name__}")
        if both := sorted(set(tables) & set(each)):
            raise Refused("restated", f"{path} states {', '.join(both)}, which the configuration states: the auditor's "
                                      "parameter is not the bindings' to restate")
        return {"params": {**each, **tables}}
    if not isinstance(each, list) or len(each) != len(ids):
        raise Refused("entries", f"{path}: params is a list of the parameters of each of the list's {len(ids)} entries "
                                 f"({', '.join(ids)}), not {type(each).__name__ if not isinstance(each, list) else len(each)}")
    out = []
    for e, mine in zip(ids, each):
        table = tables.get(e, {})
        if table and not isinstance(mine, Mapping):
            raise Refused("binding", f"{path}: {e}'s parameters are no object, and the configuration states keys of them")
        if both := sorted(set(table) & set(mine or {})):
            raise Refused("restated", f"{path} states {e}'s {', '.join(both)}, which the configuration states: the "
                                      "auditor's parameter is not the bindings' to restate")
        out.append({**mine, **table} if table else mine)
    return {"params": out}


class RunKey:
    """A key in the form `run_keys` writes (``params`` and ``seed``; or ``public_key`` alone, for a party elsewhere),
    each signature at the next leaf."""

    def __init__(self, path: Path) -> None:
        got = json.loads(Path(path).read_text())
        if got.get("params") != [RUN_KEY.N, RUN_KEY.W, RUN_KEY.H]:
            raise Refused("key", f"{path} is a key of {got.get('params')}, not {[RUN_KEY.N, RUN_KEY.W, RUN_KEY.H]}")
        self.key = lms.keygen(RUN_KEY, bytes.fromhex(got["seed"])) if "seed" in got else None
        self.public_key = lms.public_key(self.key) if self.key else bytes.fromhex(got["public_key"])
        self.q = 0

    def sign(self, message: bytes) -> bytes:
        if self.key is None:
            raise Refused("key", "this key is a public half alone: it signs nothing")
        self.q += 1
        return lms.sign_at(self.key, self.q - 1, message).encode()


def party_key(role: str, path: str) -> RunKey:
    """``role``'s key, read from ``path`` (`verity.runtime.process`'s ``keys`` with its ``key``)."""
    return RunKey(Path(path))


def verify_key(public: bytes, message: bytes, signature: bytes) -> bool:
    return lms.verify(RUN_KEY, public, message, lms.Signature.decode(RUN_KEY, signature))


def list_bindings(path: Path | None, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """A list's bindings at ``path`` (module docstring), checked against ``cfg``, each path in it made absolute from the
    file's directory; refused by name (``toml``, ``binding``)."""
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

    got = keys("the file", got, LIST_BINDINGS)
    out: dict[str, Any] = {"path": [file(f"path[{i}]", d) for i, d in enumerate(got.get("path", []))], "party": {}}
    if "params" in got:
        out["params"] = file("params", got["params"])
    for party, t in keys("[party]", got.get("party", {}), parties).items():
        t = keys(f"[party.{party}]", t, LIST_PARTY)
        mine: dict[str, Any] = {k: file(f"party.{party}.{k}", t[k]) for k in ("data", "key", "state") if k in t}
        mine |= device(f"party.{party}", t)
        subs = {}
        for sub, s in keys(f"[party.{party}.subparties]", t.get("subparties", {}),
                           [n for n in t.get("subparties", {}) if n not in parties]).items():
            s = keys(f"[party.{party}.subparties.{sub}]", s, LIST_SUBPARTY)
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


def list_roles(cfg: Mapping[str, Any], bound: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each role of the run, a party then its subparties, with its party, machine and address."""
    out = {}
    for p in cfg["party"]:
        out[p["name"]] = {"party": p["name"], "machine": p["machine"], "address": p.get("address")}
        for sub, s in bound["party"].get(p["name"], {}).get("subparties", {}).items():
            out[sub] = {"party": p["name"], "machine": p["machine"], "address": s["address"]}
    return out


def list_state(state: Path, bound: Mapping[str, Any], role: str, party: str) -> Path:
    """The role's state directory: the party's ``state`` binding for the role named after its party, so that runs of
    other configurations share what its device keeps, else ``STATE/roles/<role>``."""
    mine = bound["party"].get(party, {})
    return Path(mine["state"]) if role == party and "state" in mine else state / "roles" / role


def list_key(bound: Mapping[str, Any], role: str, party: str) -> str | None:
    mine = bound["party"].get(party, {})
    return (mine.get("subparties", {}).get(role, mine) if role != party else mine).get("key")


def list_device(bound: Mapping[str, Any], role: str, party: str) -> Mapping[str, Any]:
    """The binding the role's device is read from: its own where the role is a subparty with a ``device``, with its
    ``data``, else its party's."""
    mine = bound["party"].get(party, {})
    own = mine.get("subparties", {}).get(role, {}) if role != party else {}
    return own if "device" in own else mine


def list_unbound(cfg: Mapping[str, Any], bound: Mapping[str, Any], chosen: Sequence[str]) -> list[str]:
    """What the run of ``chosen`` lacks: the run's parameters, each chosen party's device, each role's address, and
    each role's key where some role runs elsewhere, so that every machine states the same configuration."""
    roles = list_roles(cfg, bound)
    out = [] if "params" in bound else ["params"]
    out += [f"{p}.device" for p in chosen if "device" not in bound["party"].get(p, {})]
    out += [f"{r}.address" for r, x in roles.items() if x["address"] is None]
    if any(x["party"] not in chosen for x in roles.values()):
        out += [f"{r}.key" for r, x in roles.items() if list_key(bound, r, x["party"]) is None]
    return out


def list_dry(cfg: Mapping[str, Any], bound: Mapping[str, Any], chosen: Sequence[str]) -> list[str]:
    roles = list_roles(cfg, bound)
    for p in chosen:
        mine = bound["party"].get(p, {})
        say("PLAN", {"party": p, "machine": placed(cfg)[p], "address": roles[p]["address"],
                     "device": {k: mine[k] for k in ("device", "data") if k in mine} or None,
                     "subparties": {r: x["address"] for r, x in roles.items() if x["party"] == p and r != p}})
    unbound = list_unbound(cfg, bound, chosen)
    say("DRY", {"configuration": K.digest(cfg), "parties": len(chosen), "unbound": unbound})
    return unbound


def list_listen(roles: Mapping[str, Mapping[str, Any]], here: Sequence[str]) -> dict[str, socket.socket]:
    """A socket listening at each role's address here, which `list_run` opens and hands to the role's process, so that
    the address its peers dial is the one bound (port 0: any). Port 0 is refused (``address``) where a role runs
    elsewhere, which can't learn the port bound."""
    if any(split_address(roles[r]["address"])[1] == 0 for r in here) and set(roles) - set(here):
        raise Refused("address", f"{', '.join(r for r in roles if r not in here)} run elsewhere, and an address of port "
                                 "0 is bound only where every role runs here")
    return {r: socket.create_server(split_address(roles[r]["address"])) for r in here}


def list_config(cfg: Mapping[str, Any], bound: Mapping[str, Any], keys: Mapping[str, str],
                listening: Mapping[str, socket.socket] | None = None) -> dict[str, Any]:
    """The run's configuration as the runtime reads it: the list's id, the run's parameters, the deployment's
    subparties, and each role with its machine, address (where it is ``listening``, the address bound) and the public
    half of its key (``keys``: its key's file)."""
    at = {r: "{}:{}".format(*s.getsockname()[:2]) for r, s in (listening or {}).items()}
    return {"protocol": cfg["protocol"],
            "params": list_params(cfg, bound["params"]),
            "subparties": {p: {sub: s["runs"] for sub, s in t["subparties"].items()}
                           for p, t in bound["party"].items() if t.get("subparties")},
            "party": [{"name": r, "machine": x["machine"], "address": at.get(r, x["address"]),
                       "key": RunKey(Path(keys[r])).public_key.hex()} for r, x in list_roles(cfg, bound).items()]}


def list_verdict(cfg: Mapping[str, Any], run: Mapping[str, Any], summary: Mapping[str, Any] | None,
                 state: Path, premises: Sequence[str], entries: Sequence[str] = (),
                 own: Path | None = None) -> dict[str, Any]:
    """The verdict line (module docstring) from the verifier's outcome in its run's summary, each entry's from the
    verifier's record of its run in its state directory `own` (``STATE/roles/verifier`` where None), by the id of the
    entry (``entries``, in the list's order) the run is of. A rejected list's reason is the first rejected run's in
    that record, the innermost, after its entry's id, where the record holds one inside an entry."""
    o = (summary or {}).get("outcomes", {}).get(VERIFIER) or {"outcome": None, "refused": "absent"}
    out = o["outcome"] or {}
    verdict = ("accept" if o["refused"] is None and out.get("bit") is True else
               "reject" if o["refused"] in ("rejected", "abort") else "error")
    reason = (out.get("reason") or ("left: " + ", ".join(out["left"]) if "left" in out else o["refused"])
              if verdict == "reject" else o["refused"] if verdict == "error" else out.get("reason"))
    components = {}
    if summary is not None and summary.get("run") is not None:
        f = (own or state / "roles" / VERIFIER) / "runs" / str(summary["run"]) / f"{VERIFIER}.transcript"
        if f.is_file():
            bits = [json.loads(e.data) for e in PartyLog.read(f, VERIFIER) if e.dir == "record" and e.kind == "output"]
            components = {entries[b["run"][1]]: "accept" if b["bit"] else "reject"
                          for b in bits if "run" in b and len(b["run"]) == 2 and b["run"][1] < len(entries)}
            first = next((b for b in bits if b.get("bit") is False and b.get("reason")
                          and len(b.get("run", ())) >= 2 and b["run"][1] < len(entries)), None)
            if verdict == "reject" and first is not None:
                reason = f"{entries[first['run'][1]]}: {first['reason']}"
    at = placed(cfg)
    auditor = {p["name"]: at[p["name"]] for p in cfg["party"] if p["principal"] == K.AUDITOR}
    return {"block": None, "coins": "simulated" if premises else "development", "coins_on": auditor,
            "components": components, "configuration": run["configuration"], "product": cfg["protocol"],
            "program": run.get("program"), "reason": reason, "registration": None, "run": run["run"], "simulated": list(premises),
            "verdict": verdict}


def list_unmet(cfg: Mapping[str, Any], machines: Sequence[str]) -> list[str]:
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


def list_run(cfg: Mapping[str, Any], bound: Mapping[str, Any], state: Path, chosen: Sequence[str],
             machines: Sequence[str], periods: int = 1) -> int:
    """The list's run (module docstring): every role of ``chosen``'s parties in a process of its own
    (`verity.runtime.process`), started at once and waited on; then the verdict where the verifier runs here."""
    if unbound := list_unbound(cfg, bound, chosen):
        raise Refused("unbound", f"the bindings don't bind {', '.join(unbound)}")
    if periods != 1:
        raise Refused("periods", f"a list's run is one run, not {periods} periods")
    roles = list_roles(cfg, bound)
    here = [r for r, x in roles.items() if x["party"] in chosen]
    keys = {r: list_key(bound, r, x["party"]) for r, x in roles.items()}
    run_keys(state, [r for r in here if keys[r] is None])
    keys = {r: k or str(state / "parties" / r / "key.json") for r, k in keys.items()}
    listening = list_listen(roles, here)
    config = list_config(cfg, bound, keys, listening)
    ran = head()
    run = begin(cfg, state, periods, machines, (), bound, ran)
    say("RUN", {"state": str(state), "parties": list(chosen), "roles": here, "configuration": run["configuration"],
                "periods": periods})
    (state / "processes").mkdir(parents=True, exist_ok=True)
    (state / "logs").mkdir(parents=True, exist_ok=True)
    children = {}
    for r in here:
        mine = list_device(bound, r, roles[r]["party"])
        (spec := state / "processes" / f"{r}.json").write_text(json.dumps({
            "config": config, "parties_here": [r], "mode": "live", "state_dir": str(list_state(state, bound, r, roles[r]["party"])),
            "protocol": "verity_cli.run:list_protocol", "keys": "verity_cli.run:party_key", "key": keys[r],
            "verify": "verity_cli.run:verify_key", "capabilities": mine["device"],
            "listen_fd": {r: listening[r].fileno()},
            **({"device": mine["data"]} if "data" in mine else {}), "path": bound["path"]}))
        with open(state / "logs" / f"{r}.out", "wb") as out, open(state / "logs" / f"{r}.log", "wb") as log:
            children[r] = subprocess.Popen([sys.executable, "-m", "verity.runtime.process", str(spec)], cwd=ROOT,
                                           stdout=out, stderr=log, pass_fds=[listening[r].fileno()])
        listening[r].close()
    summaries: dict[str, dict[str, Any] | None] = {}
    for r, child in children.items():
        rc = child.wait()
        lines = (state / "logs" / f"{r}.out").read_text().strip().splitlines()
        summaries[r] = json.loads(lines[-1]) if rc == 0 and lines and lines[-1].startswith("{") else None
        o = (summaries[r] or {}).get("outcomes", {}).get(r, {})
        say("PARTY", {"party": r, "exit": rc, "refused": o.get("refused") if summaries[r] else "party-died"})
        if summaries[r] is None or o.get("refused") is not None:
            print(f"{r}: {json.dumps(o, sort_keys=True, default=str)[:2000] or 'no summary'} (its log: "
                  f"{state / 'logs' / f'{r}.log'})", file=sys.stderr)
    failed = any(s is None or s["status"] != "completed" for s in summaries.values())
    if VERIFIER not in here:
        return 2 if failed else 0
    line = list_verdict(cfg, run, summaries[VERIFIER], state, list_unmet(cfg, machines), list_entries(cfg["protocol"]),
                        list_state(state, bound, VERIFIER, VERIFIER))
    say("VERDICT", line)
    (state / "record").mkdir(parents=True, exist_ok=True)
    (state / "record" / "verdicts.jsonl").write_text(json.dumps(line, sort_keys=True) + "\n")
    return 1 if line["verdict"] == "reject" else 0 if line["verdict"] == "accept" and not failed else 2


def list_main(a: argparse.Namespace, cfg: Mapping[str, Any]) -> int:
    """`verity run` of a list's configuration (module docstring)."""
    bound = list_bindings(Path(a.bindings) if a.bindings else None, cfg)
    machines = list(dict.fromkeys(a.machines or (placed(cfg).values() if a.here else [K.LOCAL])))
    at = placed(cfg)
    if a.dry_run:
        if not a.machines and (unknown := [p for p in a.party if p not in at]):
            raise Refused("unknown-party", f"{', '.join(unknown)} (the configuration's: {', '.join(at)})")
        chosen = list_plan(cfg, machines, a.party) if a.machines else list(dict.fromkeys(a.party)) or list(at)
        if (unbound := list_dry(cfg, bound, chosen)) and a.bindings:
            raise Refused("unbound", f"{a.bindings} doesn't bind {', '.join(unbound)}")
        return 0
    state = Path(a.state or tempfile.mkdtemp(prefix="verity-run-")).resolve()
    return list_run(cfg, bound, state, list_plan(cfg, machines, a.party), machines, a.periods)


def list_plan(cfg: Mapping[str, Any], machines: Sequence[str], wanted: Sequence[str] = ()) -> list[str]:
    """The parties this run runs: ``wanted``, each placed on one of ``machines``, else every party placed on them."""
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


# --- verity config -----------------------------------------------------------------------------------------------------

HEADER = ("The deployment configuration of {protocols} on the {workload} workload (`verity config new`), every party",
          "on {machine}: `verity run` this file. Parameters it doesn't state are their declarations' defaults.")


LIST_HEADER = ("The configuration of the list {protocols} on the loop (`verity config new`), every party on {machine}:",
               "`verity run THIS --bindings FILE`, the bindings giving each party's device and the run's parameters.")


def config_main(argv: Sequence[str], reg: Registry | None = None) -> int:
    ap = argparse.ArgumentParser(prog="verity config", description="Write, check or hash a configuration.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new", help="a configuration that states only its choices")
    p.add_argument("--list", metavar="ID", help=f"the list, by its spec's id: its configuration on the loop "
                   f"({K.LIST_FORMAT}), in place of --workload and --protocols")
    p.add_argument("--workload", help="the workload")
    p.add_argument("--protocols", help="the subprotocols, comma-separated: remote's "
                   "(sampled-proofs,pearl-plus,inference-only) or onsite's")
    p.add_argument("--on", dest="machine", default=K.LOCAL, metavar="MACHINE", help=f"every party's machine (default {K.LOCAL})")
    p.add_argument("--commit", help="the program's commit (default the running tree's HEAD)")
    p.add_argument("--out", help="write it here (default stdout)")
    for name in ("check", "hash"):
        sub.add_parser(name).add_argument("config", metavar="CONFIG")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "new":
            if (a.list is None) == (a.workload is None or a.protocols is None) or (a.list and (a.workload or a.protocols)):
                ap.error("new takes --list ID, or --workload W and --protocols P,...")
            if a.list is not None:
                cfg, header, said = K.new_list(a.list, list_parties, a.machine), LIST_HEADER, a.list
            else:
                reg = reg or registry()
                protocols = [x for x in a.protocols.split(",") if x]
                cfg, header, said = K.new(a.workload, protocols, reg.components, reg.workloads, a.commit or head() or "",
                                          a.machine), HEADER, " and ".join(protocols)
            text = K.render(cfg, [h.format(protocols=said, workload=a.workload, machine=a.machine) for h in header])
            if a.out:
                Path(a.out).write_text(text)
            else:
                sys.stdout.write(text)
            return 0
        cfg = load(Path(a.config), reg)
    except Refused as e:
        print(f"refused {e.name}: {e.detail}")
        return 2
    print(f"ok {K.digest(cfg)}" if a.cmd == "check" else K.digest(cfg))
    return 0


def start_main(argv: Sequence[str]) -> int:
    config, state, party = argv[:3]
    reg = registry()
    cfg, start = load(Path(config), reg), reg.starts[party]
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    start.serve(cfg, Path(state))
    stopping.wait()
    start.stop(cfg, Path(state))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "party":
        return party_main(args[1:])
    if args and args[0] == "start":
        return start_main(args[1:])
    raise SystemExit("python -m verity_cli.run party|start CONFIG STATE PARTY MACHINE... (verity run CONFIG runs the "
                     "parties)")


if __name__ == "__main__":
    raise SystemExit(main())
