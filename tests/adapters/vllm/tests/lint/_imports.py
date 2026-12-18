"""The integration's internal import graph and the layer map, for the P2/P4/P9 lints; and which modules of ``verity``
are core (``core``, ``core_less_definitions``), for P1, ``conftest.py``'s guard and the boundary tests of ``tests/program``.

An edge is one import statement in a library module that names another library module of ``verity_vllm``: module-level and
function-level (lazy) imports alike, plus ``importlib.import_module`` with a literal name.  ``from pkg import name``
resolves to the submodule ``pkg.name`` when that module exists, else to ``pkg``.

``LAYER`` places every module in the layer of its piece (longest prefix wins).  The order, top to bottom, is the
package root (``adapter``, ``serves``), ``replay|check``, ``compiler``, ``recorder``, ``dispatch``, ``models``, ``base``,
with ``tests`` above the root.  ``OPTIONAL`` names the packages a tree may hold or not.  Peers in one layer
(``replay|check``) may import each other; no rule restricts a peer edge.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cache
from typing import TypeGuard

from . import _ratchet as R

LAYERS = ("tests", "adapter", "replay|check", "compiler", "recorder", "dispatch", "models", "base")
RANK = {name: len(LAYERS) - i for i, name in enumerate(LAYERS)}

LAYER = {
    "verity_vllm": "adapter",
    "verity_vllm.check": "replay|check",
    "verity_vllm.replay": "replay|check",
    "verity_vllm.compiler": "compiler",
    "verity_vllm.recorder": "recorder",
    "verity_vllm.dispatch": "dispatch",
    "verity_vllm.models": "models",
    "verity_vllm.base": "base",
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
SIDES_LESS_DEFINITIONS: dict[str, bool] = {**SIDES, "op_circuits": False}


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
