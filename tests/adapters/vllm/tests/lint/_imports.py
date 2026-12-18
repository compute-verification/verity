"""The integration's internal import graph and the layer map, for the P2/P4/P9 lints; and which modules of ``verity``
are core (``core``, ``core_less_definitions``), for P1, ``conftest.py``'s guard and the boundary tests of ``tests/program``.

An edge is one import statement in a library module that names another library module (``verity_vllm``'s, the
served circuits' Definitions in ``verity_vllm.definitions`` among them, in the ``program`` layer): module-level and
function-level (lazy) imports alike, plus ``importlib.import_module`` with a literal name.  ``from pkg import name``
resolves to the submodule ``pkg.name`` when that module exists, else to ``pkg``.

``LAYER`` places every module in the layer of its top-level package (longest prefix wins).  The order, top to bottom,
is ``pipeline``, ``check``, ``acquire``, ``observe|commit``, ``engine``, ``query|correspondence``,
``program``, ``collectives``, ``config``, core, with ``tests`` above ``pipeline``.  The modules bound for core sit in
``core``, ``target_family`` (bound for ``config.py``) sits in ``config``, and ``predict``, which imports ``pipeline``,
sits in ``pipeline``; ``protocols.linear``, the linear site ``engine.kv_blocks`` attaches, sits in ``engine``.  ``OPTIONAL`` names the packages a
tree may hold or not (a private protocol's driver).  ``engine.hooks``, the one owner of
runtime patches, ``engine.env``, the one writer of vLLM's env pins, ``settings``,
the environment's registry, ``messages``, the schemes' exchange, and ``log``, the logger, import nothing from the package
but ``settings`` and sit in ``core`` so every layer may call them.  Peers in one layer
(``observe|commit``, ``query|correspondence``) may import each other; no rule restricts a peer edge.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cache
from typing import TypeGuard

from . import _ratchet as R

LAYERS = ("tests", "pipeline", "check", "acquire", "observe|commit", "engine", "query|correspondence",
          "program", "collectives", "config", "core")
RANK = {name: len(LAYERS) - i for i, name in enumerate(LAYERS)}

LAYER = {
    "verity_vllm": "pipeline",
    "verity_vllm.pipeline": "pipeline",
    "verity_vllm.check": "check",
    "verity_vllm.acquire": "acquire",
    "verity_vllm.protocols": "acquire",                 # installs beside the taps; imports engine.hooks, commit, config
    "verity_vllm.protocols.linear": "engine",                  # the linear site on vLLM's layers; imports only messages, engine.hooks, errors
    "verity_vllm.observe": "observe|commit",
    "verity_vllm.commit": "observe|commit",
    "verity_vllm.engine": "engine",
    "verity_vllm.query": "query|correspondence",
    "verity_vllm.correspondence": "query|correspondence",
    "verity_vllm.program": "program",
    "verity_vllm.definitions": "program",                        # the served circuits' Definitions, held to P9 as they stood
    "verity_vllm.program.predict": "pipeline",                         # the Program ahead of time: imports pipeline, check, acquire, engine
    "verity_vllm.engine.collectives": "collectives",
    "verity_vllm.config": "config",
    "verity_vllm.target_family": "config",                     # -> config.py
    "verity_vllm.engine.profiles.engine_pin": "config",        # the checkpoint pins; imports nothing from verity_vllm
    "verity_vllm.engine.profiles.vllm_build": "config",        # the pinned vLLM build; imports nothing from verity_vllm
    "verity_vllm.engine.profiles.row_ids": "config",           # the row-id grammar; imports nothing from verity_vllm
    "verity_vllm.engine.profiles.cards": "config",             # the GPU card files a target reads; imports options, engine_pin
    "verity_vllm.program.frontend.protocol_set": "config",     # the protocol-set grammar; imports nothing from verity_vllm
    "verity_vllm.check.workloads": "config",                   # the workloads table; imports only settings, options, engine_pin
    "verity_vllm.engine.hooks": "core",                        # the patch owner; imports nothing from verity_vllm
    "verity_vllm.engine.env": "core",                          # the vLLM env pins; imports nothing from verity_vllm
    "verity_vllm.settings": "core",                            # the environment's registry; imports nothing from verity_vllm
    "verity_vllm.gc_tuning": "core",                           # the offline processes' GC thresholds; imports only settings
    "verity_vllm.log": "core",                                 # the logger; imports nothing from verity_vllm
    "verity_vllm.messages": "core",                            # the schemes' exchange; imports only settings
    "verity_vllm.commit.challenge": "core",                    # -> verity.commitments.randomness; imports nothing from verity_vllm
    "verity_vllm.records": "core",                             # the typed stage records; imports nothing else from verity_vllm
    "verity_vllm.errors": "core",                              # the one Refused; imports nothing from verity_vllm
    "verity_vllm.options": "core",                             # the subcommands' options; imports nothing from verity_vllm
    "verity_vllm.engine.served_seed": "core",                  # the served seed rule's functions; imports only engine.hooks
}

#: the packages a tree may not hold: placed where present
OPTIONAL: tuple[str, ...] = ()

#: the packages whose modules are graph nodes
LIBRARY_PACKAGES = ("verity_vllm",)

#: The replay drivers (check/replay/) and the determinism value checks.
VALUE_CHECK_MODULES = tuple(f"verity_vllm.{m}" for m in (
    "check.replay", "check.oracle_compare", "check.match_oracle", "check.producers"))

#: The verdict's names.
VERDICT_MODULES = ("verity_vllm.check.verdict_names",)


def layer_of(module: str) -> str:
    parts = module.split(".")
    for i in range(len(parts), 0, -1):
        hit = LAYER.get(".".join(parts[:i]))
        if hit:
            return hit
    raise KeyError(module)


def in_group(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in prefixes)


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    file: str
    line: int
    symbol: str


@cache
def modules() -> dict[str, str]:
    """module name -> file (relative to adapters/vllm) for every library module."""
    return {R.module_name(p): R.rel(p) for p in R.library_files()}


def _resolve(target: str, known: dict[str, str]) -> str | None:
    parts = target.split(".")
    for i in range(len(parts), 0, -1):
        cand = ".".join(parts[:i])
        if cand in known:
            return cand
    return None


@cache
def edges() -> tuple[Edge, ...]:
    known = modules()
    out: list[Edge] = []
    for p in R.library_files():
        mod = R.module_name(p)
        is_pkg = p.name == "__init__.py"
        pkg = mod if is_pkg else mod.rpartition(".")[0]
        f = R.rel(p)
        for node, symbol in R.walk(R.parse(p)):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    anchor = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                    base = ".".join([*anchor, *([base] if base else [])])
                targets = [name if name in known else base
                           for name in (f"{base}.{a.name}" for a in node.names)]
            else:
                lit = R.dynamic_module(node) if isinstance(node, ast.Call) else None
                if lit:
                    targets = [lit]
            for t in targets:
                if not in_group(t, LIBRARY_PACKAGES):
                    continue
                dst = _resolve(t, known)
                if dst and dst != mod:
                    assert isinstance(node, (ast.stmt, ast.expr)), "an edge is read from an import or a call"
                    out.append(Edge(mod, dst, f, node.lineno, symbol))
    return tuple(out)


def unique_edges(pred) -> dict[tuple[str, str], Edge]:
    """(src, dst) -> first edge, for the edges satisfying ``pred``."""
    out: dict[tuple[str, str], Edge] = {}
    for e in edges():
        if pred(e) and (e.src, e.dst) not in out:
            out[(e.src, e.dst)] = e
    return out


def sccs(nodes: set[str], adj: dict[str, set[str]]) -> list[list[str]]:
    """Strongly connected components with more than one node (Tarjan, iterative)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on: set[str] = set()
    stack: list[str] = []
    out: list[list[str]] = []
    counter = 0
    for root in sorted(nodes):
        if root in index:
            continue
        work = [(root, iter(sorted(adj.get(root, ()))))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(sorted(adj.get(w, ())))))
                    advanced = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    out.append(sorted(comp))
    return sorted(out)


# Which modules of ``verity`` the integration's own guards and boundary tests call core.
# Core is ``verity`` less three sets that sit under it: what was put there from outside core (the multiproofs, Flock, and
# under ``verity.circuits`` the catalog, the silicon, the targets, the kernels and private circuits), the parties'
# platform (a party, what a protocol declares, the configuration, the channel, the device, the runtime, the
# attestations, the LMS scripts and the auditor's devices) and the measuring code that came from ``benchmarks/``.  A
# protocol's verifier and prover are core, and so are the claims and the registered hardware's records.

#: whether a module is core's, by the longest of these prefixes that covers its name
SIDES: dict[str, bool] = {
    "verity": True,
    "verity.circuits.kernels": False,
    "verity.circuits.ops": False,
    "verity.circuits.private_circuits": False,
    "verity.circuits.silicon": False,
    "verity.circuits.targets": False,
    "verity.commitments.multiproof": False,
    "verity.protocols.proof.flock": False,
    "verity.channel": False,
    "verity.commitments.attest": False,
    "verity.commitments.lms": False,
    "verity.build": False,
    "verity.site.device": False,
    "verity.party": False,
    "verity.protocol": False,
    "verity.protocols.accounting.network.attester.program.lean": False,
    "verity.protocols.accounting.memory.pous.attester": False,
    "verity.protocols.accounting.memory.pous.attester.challenger_session": True,
    "verity.protocols.accounting.memory.pous.attester.memory_attester": True,
    "verity.runtime": False,
    "verity.protocols.accounting.memory.poub.attester": False,
    "verity.protocols.accounting.memory.poub.verifier.poub_session": False,
    "verity.protocols.accounting.compute.pouw.prover.clear": False,
    "verity.protocols.accounting.compute.pouw.verifier.receipts": False,
    "verity.protocols.run": False,
}
#: the same for a test of what the Definitions import: the integration's Definitions are not core
SIDES_LESS_DEFINITIONS: dict[str, bool] = {**SIDES, "verity_vllm.definitions": False}


def _side(name: str | None, sides: dict[str, bool]) -> bool:
    if not name:
        return False
    covering = [p for p in sides if name == p or name.startswith(p + ".")]
    return bool(covering) and sides[max(covering, key=len)]


def core(name: str | None) -> TypeGuard[str]:
    """Whether ``name`` is a module of core (``SIDES``)."""
    return _side(name, SIDES)


def core_less_definitions(name: str | None) -> TypeGuard[str]:
    """Whether ``name`` is a module of core, the integration's Definitions left out (``SIDES_LESS_DEFINITIONS``)."""
    return _side(name, SIDES_LESS_DEFINITIONS)
