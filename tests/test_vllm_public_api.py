"""Outside `adapters/vllm/`, code imports the vLLM integration (`verity_vllm`) only through its public interfaces.

``PUBLIC`` names each public module and the interface it is. Outside code may import it, and takes from it only the names
its ``__all__`` lists. Each public module states ``__all__`` as a literal, binds every name in it (at top level, or under
``TYPE_CHECKING`` with a module ``__getattr__`` that loads it), and annotates every parameter and return of each function
it exports and of each public method of each class it exports.

``KNOWN`` lists every other module of the package that outside code imports today, and ``KNOWN_PRIVATE`` every ``_name``
it takes from one. Both only shrink: a new outside import of a module outside ``PUBLIC`` fails, and so does a listed one
that is gone, so the lists stay exact. Move an importer onto a public interface (growing the interface when it lacks what
the importer needs) and delete the line.

An import is what `tests/test_integration_boundaries.py` counts: an import statement, a string handed to
``importlib.import_module``, ``__import__`` or ``pytest.importorskip``, or a ``"module:attr"`` string. ``from P import n``
imports the module ``P.n`` when that is a module of the package, else the name ``n`` of ``P``. A stand-in module a test
builds under a package name (``ModuleType("verity_vllm.x")``) is not an import.

A name is taken from a module by ``from M import n``, by a ``"M:n"`` string, or through the module: ``m.n``, read, set or
deleted, and ``getattr``, ``setattr``, ``delattr`` or ``patch.object`` of ``m`` and a literal ``"n"`` (so pytest's
``monkeypatch.setattr(m, "n", v)``). ``m`` is a name that the nearest scope binding it binds to the module by an import
(``import M as m``, ``from P import m``, ``m = importlib.import_module("M")``), or ``verity_vllm.a.b`` under an
``import verity_vllm...``; a local variable of an alias's name is not the module. Through a module, ``m.s`` reaches the
module ``M.s`` when that is one, as ``from M import s`` does. A module's own dunder attributes (``__name__``,
``__file__``) are no part of an interface, and ``hasattr`` takes nothing. Not seen: a name taken through a module that
was handed to a function, returned from one or kept in a container or an attribute, a name computed at run time, and a
dotted string handed to a patcher (``monkeypatch.setattr("verity_vllm.a.b.n", v)``).
"""
from __future__ import annotations

import ast
import functools
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = "adapters/vllm/"
PACKAGE = "verity_vllm"
PACKAGE_DIR = ROOT / INTEGRATION / PACKAGE
MODULE_ATTR = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")
IMPORT_CALLS = {"import_module", "__import__", "importorskip"}
#: the calls that take a module and a name of it (`object`: mock's `patch.object`)
NAME_CALLS = {"getattr", "setattr", "delattr", "object"}
DUNDER = re.compile(r"__\w+__")
#: what a name is local to; a class body's names are read by nothing below it, so they shadow nothing
SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
#: files outside the integration whose `verity_vllm` strings are data, not imports, each with why
NOT_SCANNED = {
    "tests/test_vllm_public_api.py": "this file",
    "tests/test_module_strings.py": "its exemptions name modules that don't resolve, as data",
}

#: The public modules: module -> the interface it is (I1..I10).
PUBLIC = {
    "verity_vllm": "I1: the pinned engine (LLM), its pin, its spec, its target and the serving device's target and execution",
    "verity_vllm.replay.profiles.generic": "I2: the profile a capture of a derived role folds under (build_profile), "
                                                "from its role, its config and its KV cache dtype, which benchmarks/fold_widths reads",
    "verity_vllm.serves": "I1: what the adapter serves (SERVES: its model, vocabulary and window class) and the door "
                                 "an input dataset passes before it is sent, which `verity run` reads a configuration's "
                                 "dataset through",
    "verity_vllm.base.private_names": "I1: the private names (load) and the one matcher over them (private): which "
                                          "files of a run no keeper keeps, which benchmarks/serve_tax states",
    "verity_vllm.base.settings": "I1: the record of the value settings in force in an environment (record): each variable set "
                            "there that can change what is computed or committed, a credential by name only, and their "
                            "digest, which benchmarks/serve_tax writes into an arm's meta.json and a replay's replay.json",
    "verity_vllm.base.serve_mirror": "I1: a record's public fields by kind: check_kinds refuses a table of fields whose "
                                         "kind is not one of verity.channel's public kinds, and project keeps a record's "
                                         "named fields and drops the rest; benchmarks/prod_repro states its NAMED in it",
    "verity_vllm.recorder.handle": "I2: a built engine's vLLM objects",
    "verity_vllm.recorder.served_seed": "I1: the seed a served request is sampled under (its own, the public default for a greedy "
                                      "one, or derived from its window's seed coin and its id) and the windows' seed coins",
    "verity_vllm.recorder.step_trace": "I2: the scheduler's step trace of an in-process engine core (StepTrace) and its "
                                     "reader, which serve-openai records and benchmarks/serve_tax times and replays",
    "verity_vllm.replay.sampler_capture": "I2: chosen requests' logits rows and ids at a replaying engine's sampler, held "
                                          "across ranks and written as a token select's span, which benchmarks/serve_tax's "
                                          "replay and rebuild take",
    "verity_vllm.recorder.core_gate": "I2: the engine core's one seam between steps (EngineCoreGate): gates that hold its "
                                    "input loop and edges that act between two steps once nothing is in flight",
    "verity_vllm.tracing.meta_inventory": "I2: a serving rank's kernel inventory (rank_inventory): its loaded model's modules "
                                         "and kernel attributes, the device facts vLLM answers and the process-wide kernel "
                                         "switches, which benchmarks/route_capture writes beside its capture",
    "verity_vllm.recorder.admission": "I2: the admission and release hook on a scheduler (install), which a tick gate admits by",
    "verity_vllm.recorder.hooks": "I2: the one owner of runtime patches: the patches one component installs on an engine and puts "
                                "back (Hooks, Patch, patch, wrap, patched, triton_launch), a hook run at a module's import "
                                "(OnImport) and the patches installed now (live), which the harness's arms and engine install "
                                "under",
    "verity_vllm.recorder.env": "I1: the engine's environment, written before torch and vLLM are imported: vLLM's pinned and served "
                              "variables (ENGINE, pin, served_defaults, apply_engine), a target's (apply_target), a fresh "
                              "compile and its directories (apply_compile_fresh, compile_dirs, own_compile_dirs, own_inductor_dir, "
                              "INDUCTOR_DIR_MARK), which the harness's engine writes",
    "verity_vllm.models.dense_generic": "I1: a checkpoint role's HF config.json: the checkpoints the manifests "
                                                 "pin (MANIFEST, checkpoint_entries), a pin's config (pinned_hf_config, "
                                                 "find_hf_config, hf_snapshot) and its profile module's name, which "
                                                 "benchmarks/inference_only reads",
    "verity_vllm.models.stand_in": "I1: GLM-5.3's one-card stand-in: its registered config cut in layers, "
                                            "routed experts and heads (cut) and a checkpoint directory of it with a "
                                            "checkpoint's tokenizer and no weight (stand_in), which benchmarks/serve_tax "
                                            "serves from random weights",
    "verity_vllm.replay.events": "I2: the observation log's event vocabulary (schema verity-capture/log/v1), the facts a "
                                  "capture writes about one eager execution, which benchmarks/one_stage's a11 reads",
    "verity_vllm.replay.log": "I2: the observation log's reader (read_log, split_steps, header_of), with no GPU and no "
                               "vLLM, which benchmarks/one_stage's a11 reads",
    "verity_vllm.check.call_eval": "I2: a folded Call evaluated on its captured operands and held to the capture's output "
                                         "snapshots (operands, call_twin, producer_words, write_events), which "
                                         "benchmarks/one_stage's a11 runs",
    "verity_vllm.replay.fold.fold": "I2: the fold of an observation log and a profile into an unexpanded Program (fold, "
                                     "FoldResult, summarize), which benchmarks/one_stage's a11 runs",
    "verity_vllm.compiler.step_needs": "I7: what the DSA decoder calls for one served engine step at its launch, each "
                                              "refusal counted in its place, which benchmarks/route_capture's gap reads",
    "verity_vllm.compiler.phi": "I7: what a serve registers before execution, φ: its model, target and execution "
                                       "(Phi, served_phi), which benchmarks/inference_only builds from",
    "verity_vllm.dispatch.kernel_readback": "I7: what a built model's layers execute, read back: the int8 scope "
                                                    "(int8_exact_of), the FP8 linear kernel and the experts class, each one "
                                                    "value over the layers",
    "verity_vllm.tracing.derive": "I7: a Program derived under the vLLM adapter's rules, its profiles' vocabulary "
                                                "and its served seed and length rules (derive, derive_report), which "
                                                "benchmarks/network_sim derives its served Program with",
    "verity_vllm.check.workload_file": "I1: a workload file, fetched from the evidence store when absent and checked against "
                                          "its digest",
    "verity_vllm.recorder.carried_pool": "I1: the carried pool at each of the cut's window edges under vLLM's own OpenAI server: its "
                                         "general plugin (register, the boundary edge of the engine core's seam), which copies the pool's "
                                         "index and rows out, configured by VERITY_CARRIED_POOL, and load, which starts a rerun's engine "
                                         "from an edge; benchmarks/serve_tax serves and reruns under it",
    "verity_vllm.recorder.cut_plugin": "I1: the carried pool's cut at each window edge under vLLM's own OpenAI server: its "
                                       "general plugin (register, an edge of the engine core's seam) and ASGI middleware "
                                       "(SentFeed), configured by VERITY_CUT, which the trace corpus's cut traces serve under",
    "verity_vllm.replay.window_rerun": "I1: a served window rerun on a second engine from the carried pool it opened: the "
                                         "engine started once and handed window after window (Rerun), each as the caller "
                                         "reads it from serving's record (Window, Arrival), the steps a window names "
                                         "recorded by the observer on every rank (observe, observed); "
                                         "benchmarks/serve_tax's epoch.py builds the engine an epoch's blocks are "
                                         "replayed on",
    "verity_vllm.recorder.epoch_plugin": "I1: an epoch's record under vLLM's own OpenAI server: its general plugin "
                                         "(register), configured by VERITY_EPOCH, and the names of an epoch's files; "
                                         "benchmarks/serve_tax's prod-epoch arm serves under it",
    "verity_vllm.adapter": "I1: the adapter's interface to Verity's prover: what it registers (Adapter.registration_inputs) and "
                           "each epoch's advice, circuit in Core's form and block values (Epoch), which benchmarks/serve_tax's "
                           "epoch.py begins its epoch through",
    "verity_vllm.replay.epoch_record": "I1: the adapter's own record of an epoch (EpochRecord: its description, its stage-one "
                                       "and call blocks, their interiors and replays), which benchmarks/serve_tax's epoch.py "
                                       "measures",
    "verity_vllm.compiler.epoch_circuit": "I1: an epoch's description read back (read, Description), which "
                                          "benchmarks/serve_tax's epoch.py samples calls from and holds to the fold",
    "verity_vllm.compiler.wiring": "I1: what a described step's units are held to a fold's by (digest, first_difference), "
                                   "which benchmarks/serve_tax's epoch.py reports",
    "verity_vllm.replay.digests": "I1: the digests an observer keeps of the values a replay's steps produce: their records "
                                   "(DIGEST), as Epoch.interior returns them, and their files, which "
                                   "benchmarks/serve_tax's tests write as an observer does",
    "verity_vllm.check.checkpoint_index": "I7: a checkpoint of record's safetensors shards, each tensor's byte range read "
                                          "by positioned reads, and the shard pin (CheckpointIndex), which "
                                          "benchmarks/one_stage and benchmarks/spot_proved stage from",
    "verity_vllm.check.fp8_ue8m0": "I7: the block-FP8 weights vLLM rewrites at load, as the weights of record hold them "
                                   "(Rewrites, build_roles, requant, absorbed), which benchmarks/one_stage and "
                                   "benchmarks/spot_proved stage from",
    "verity_vllm.models.model": "I7: what a model configuration is, and the roots that are functions of it (config_of, "
                                 "cos_sin_table, INT8_EXACT_QUANT), which benchmarks/prove_path and benchmarks/inference_only "
                                 "build under",
    "verity_vllm.base.messages": "I1: the messages between the adapter and the prover: the process's exchange, through which "
                            "the adapter's hooks emit verity.hooks events and schemes file their requests (current), "
                            "which benchmarks/pouw's Pearl-C arms file their kernel through",
}

#: Every other module of the package that outside code imports. Move its importers onto a public interface and delete it.
KNOWN = frozenset({
    "verity_vllm.check.fold_compare",
    "verity_vllm.replay.build",
    "verity_vllm.dispatch.engine_classes",
    "verity_vllm.tracing.derive_examples",
})

#: Every private name outside code takes from a module of the package, by an import or through the module. Move its
#: readers off it and delete it.
KNOWN_PRIVATE = frozenset({
    ('verity_vllm.check.fold_compare', '_NP'),
    ('verity_vllm.check.fold_compare', '_attach_specs'),
})

_SHARED_WORDS = "until the shared word primitives move below both adapters"

#: Single imports of a module neither PUBLIC nor KNOWN: (file, module) -> why it stands. Move the import and delete it.
KNOWN_SITES = {
}


@dataclass(frozen=True)
class Site:
    file: str
    line: int
    module: str
    name: str | None


def _module_file(module: str) -> Path | None:
    base = PACKAGE_DIR.parent.joinpath(*module.split("."))
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.is_file():
            return p
    return None


def _called(call: ast.Call) -> str | None:
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", None)


def _import_call(node: ast.AST | None) -> str | None:
    """The module of the package a call such as `importlib.import_module("verity_vllm.llm")` names."""
    if (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
            and _called(node) in IMPORT_CALLS and node.args[0].value.split(".")[0] == PACKAGE):
        return node.args[0].value
    return None


def _reach(tree: ast.Module) -> tuple[dict[ast.AST, ast.AST], Callable[[ast.AST, list[str]], tuple[str | None, list[str]]]]:
    """Each node's parent, and `reach(expression, names)`: the module of the package that `expression.names...` reaches,
    with the names it takes past that module, or None when the expression's first name is no module of the package there.
    A name is a module where the nearest scope binding it binds it by an import of the package (an import in a scope
    wins over the scope's other bindings of the name)."""
    parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    bound: dict[ast.AST, dict[str, str | None]] = {}       # scope -> name -> the module it is there, None for any other binding

    def scope(node: ast.AST) -> ast.AST:
        node = parent[node]
        while not isinstance(node, SCOPES):
            node = parent[node]
        return node

    def bind(node: ast.AST, name: str, module: str | None = None) -> None:
        names = bound.setdefault(scope(node), {})
        names[name] = module or names.get(name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                bind(node, a.asname or top, (a.name if a.asname else top) if top == PACKAGE else None)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                sub = f"{node.module}.{a.name}"
                bind(node, a.asname or a.name, sub if node.level == 0 and sub.split(".")[0] == PACKAGE and _module_file(sub) else None)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            holder = parent[node]
            bind(node, node.id, _import_call(holder.value) if isinstance(holder, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) else None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bind(node, node.name)
        elif isinstance(node, ast.arg):
            bind(node, node.arg)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            bind(node, node.name)

    def reach(node: ast.AST, names: list[str]) -> tuple[str | None, list[str]]:
        while isinstance(node, ast.Attribute):
            names = [node.attr, *names]
            node = node.value
        if not isinstance(node, ast.Name):
            return None, names
        at = scope(node)
        while node.id not in bound.get(at, {}) and not isinstance(at, ast.Module):
            at = scope(at)
        module = bound.get(at, {}).get(node.id)
        while module and names and _module_file(f"{module}.{names[0]}"):
            module, names = f"{module}.{names[0]}", names[1:]
        return module, names

    return parent, reach


def _sites_in(path: str, text: str) -> list[Site]:
    out = []
    ours = lambda m: m.split(".")[0] == PACKAGE   # noqa: E731
    tree = ast.parse(text, filename=path)
    parent, reach = _reach(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [Site(path, node.lineno, a.name, None) for a in node.names if ours(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and ours(node.module):
            for a in node.names:
                sub = f"{node.module}.{a.name}"
                out.append(Site(path, node.lineno, sub, None) if _module_file(sub) else Site(path, node.lineno, node.module, a.name))
        elif _import_call(node):
            out.append(Site(path, node.lineno, _import_call(node), None))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and MODULE_ATTR.fullmatch(node.value) and ours(node.value):
            module, _, name = node.value.partition(":")
            out.append(Site(path, node.lineno, module, name))
        elif isinstance(node, ast.Attribute) and not isinstance(parent[node], ast.Attribute):
            module, names = reach(node, [])
            if module and not (names and DUNDER.fullmatch(names[0])):
                out.append(Site(path, node.lineno, module, names[0] if names else None))
        elif (isinstance(node, ast.Call) and _called(node) in NAME_CALLS and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
              and isinstance(node.args[1].value, str)):
            module, names = reach(node.args[0], [node.args[1].value])
            if module and len(names) < 2 and not (names and DUNDER.fullmatch(names[0])):
                out.append(Site(path, node.lineno, module, names[0] if names else None))
    return out


@functools.cache
def sites() -> tuple[Site, ...]:
    """Every import of the package by a tracked Python file outside the integration."""
    files = subprocess.run(["git", "grep", "-l", "-F", PACKAGE, "--", "*.py", f":!{INTEGRATION}", f":!tests/{INTEGRATION}"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    return tuple(s for f in files if f not in NOT_SCANNED for s in _sites_in(f, (ROOT / f).read_text(encoding="utf-8")))


@functools.cache
def exported(module: str) -> tuple[str, ...]:
    """A public module's `__all__`, as the literal it states."""
    for node in ast.parse(_module_file(module).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            value = ast.literal_eval(node.value)
            assert isinstance(value, (list, tuple)) and all(isinstance(n, str) for n in value), f"{module}.__all__ is no list of names"
            return tuple(value)
    raise AssertionError(f"{module} is in PUBLIC but states no __all__: list the names outside code may import from it")


def _definitions(module: str) -> dict[str, tuple[str, ast.AST | None]]:
    """name -> (where it is bound: "top", "type-checking" or "lazy", its def or class node when this module defines it, or the
    module it imports it from)."""
    path = _module_file(module)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, tuple[str, ast.AST | str | None]] = {}
    package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]

    def bind(nodes, where):
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out[n.name] = (where, n)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    out.update({x.id: (where, None) for x in ast.walk(t) if isinstance(x, ast.Name)})
            elif isinstance(n, ast.ImportFrom):
                src = n.module if n.level == 0 else ".".join([*package[:len(package) + 1 - n.level], *filter(None, [n.module])])
                out.update({a.asname or a.name: (where, f"{src}.{a.name}") for a in n.names})
            elif isinstance(n, ast.If) and "TYPE_CHECKING" in ast.unparse(n.test):
                bind(n.body, "type-checking")

    bind(tree.body, "top")
    lazy = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "__getattr__"), None)
    if lazy is not None:
        text = ast.unparse(lazy) + "\n" + "\n".join(ast.unparse(n) for n in tree.body if isinstance(n, ast.Assign))
        out.update({k: ("lazy", v[1]) for k, v in out.items() if v[0] == "type-checking" and repr(k) in text})
    return out


def _untyped(fn: ast.FunctionDef | ast.AsyncFunctionDef, method: bool) -> list[str]:
    a = fn.args
    params = [*a.posonlyargs, *a.args, *a.kwonlyargs, *([a.vararg] if a.vararg else []), *([a.kwarg] if a.kwarg else [])]
    static = any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in fn.decorator_list)
    if method and not static and params:
        params = params[1:]
    return [p.arg for p in params if p.annotation is None] + (["return"] if fn.returns is None else [])


def _resolve(module: str, name: str) -> tuple[str, ast.AST | None]:
    """Where `name`, as `module` binds it, is defined: (module, its def or class node, None for any other binding)."""
    where, what = _definitions(module).get(name, (None, None))
    if isinstance(what, str):
        parent, _, leaf = what.rpartition(".")
        if _module_file(what) or not _module_file(parent):
            return what, None                                # a module, or a name from outside the package: not ours to annotate
        return _resolve(parent, leaf)
    return module, what


def untyped(module: str) -> list[str]:
    """`module.name(param)` for each parameter or return of the module's exported functions and public methods without an
    annotation."""
    out = []
    for name in exported(module):
        home, node = _resolve(module, name)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out += [f"{home}.{name}({p})" for p in _untyped(node, method=False)]
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not m.name.startswith("_") or m.name in ("__init__", "__call__")):
                    out += [f"{home}.{name}.{m.name}({p})" for p in _untyped(m, method=True)]
    return out


def test_each_public_module_states_binds_and_types_its_interface():
    for module in PUBLIC:
        assert _module_file(module), f"PUBLIC names {module}, which is no module of {INTEGRATION}{PACKAGE}"
        defs = _definitions(module)
        unbound = [n for n in exported(module) if defs.get(n, ("type-checking",))[0] == "type-checking" and not _module_file(f"{module}.{n}")]
        assert not unbound, (f"{module}.__all__ lists names it doesn't bind at top level (or load in its __getattr__ when "
                             f"bound only under TYPE_CHECKING): {unbound}")
    missing = [u for module in PUBLIC for u in untyped(module)]
    assert not missing, "a public interface is typed: annotate\n  " + "\n  ".join(missing)


def test_outside_code_imports_only_public_names_and_known_modules():
    bad = []
    for s in sites():
        if s.module in PUBLIC:
            if s.name is not None and s.name not in exported(s.module):
                bad.append(f"{s.file}:{s.line}: {s.name} is not in {s.module}.__all__ (import a listed name, or list it there "
                           "if it is part of that interface)")
        elif s.module not in KNOWN and (s.file, s.module) not in KNOWN_SITES:
            public = ", ".join(sorted(PUBLIC))
            bad.append(f"{s.file}:{s.line}: imports {s.module}, which is not a public interface of {PACKAGE}: import from one of "
                       f"{public} (or grow the interface the import needs, with __all__ and annotations, and add it to PUBLIC in "
                       "tests/test_vllm_public_api.py); KNOWN only shrinks")
        if s.name is not None and s.name.startswith("_") and (s.module, s.name) not in KNOWN_PRIVATE:
            bad.append(f"{s.file}:{s.line}: takes {s.module}.{s.name}, a private name: use a public one")
    assert not bad, "\n".join(bad)


def test_the_allowlists_are_exact():
    reached = {s.module for s in sites()} - set(PUBLIC)
    private = {(s.module, s.name) for s in sites() if s.name is not None and s.name.startswith("_")}
    gone = sorted(KNOWN - reached)
    gone_private = sorted(KNOWN_PRIVATE - private)
    gone_sites = sorted(set(KNOWN_SITES) - {(s.file, s.module) for s in sites()})
    assert not (gone or gone_private or gone_sites), (
        "nothing outside the integration imports these any more; delete them from tests/test_vllm_public_api.py:\n"
        + "\n".join([*(f'    "{m}",' for m in gone), *(f"    {p!r}," for p in gone_private),
                     *(f"    {p!r}: ...," for p in gone_sites)]))
    assert not {m for _, m in KNOWN_SITES} & (KNOWN | set(PUBLIC)), "a KNOWN_SITES module is KNOWN or PUBLIC: delete its sites"
    assert not KNOWN & set(PUBLIC), f"a public module is not also KNOWN: delete {sorted(KNOWN & set(PUBLIC))} from KNOWN"


def test_the_scan_sees_each_form_and_the_tree():
    text = ("import verity_vllm.recorder.handle\nfrom verity_vllm import LLM\nfrom verity_vllm.base import settings\nfrom verity_vllm.dispatch.config import _x\n"
            "importlib.import_module('verity_vllm.llm')\npytest.importorskip('verity_vllm.dispatch.config')\nX = 'verity_vllm.llm:LLM'\n"
            "import verity_flock\nM = ModuleType('verity_vllm.not_an_import')\n")
    got = {(s.module, s.name) for s in _sites_in("x.py", text)}
    assert got == {("verity_vllm.recorder.handle", None), ("verity_vllm", "LLM"), ("verity_vllm.base.settings", None),
                   ("verity_vllm.dispatch.config", "_x"), ("verity_vllm.llm", None), ("verity_vllm.dispatch.config", None), ("verity_vllm.llm", "LLM")}
    assert ("tests/benchmarks/one_stage/test_spot_stage_bmm.py", "verity_vllm", "TargetProfile") in {(s.file, s.module, s.name) for s in sites()}
    assert not any(s.file.removeprefix("tests/").startswith(INTEGRATION) for s in sites())
    assert all((ROOT / f).is_file() for f in NOT_SCANNED)


def test_the_scan_sees_a_name_taken_through_a_module():
    text = ("import verity_vllm.recorder.handle\nimport verity_vllm.dispatch.config as c\nfrom verity_vllm import recorder as e\n"
            "m = importlib.import_module('verity_vllm.llm')\n"
            "c.a.b()\nc._b = 1\ndel c.c\ngetattr(c, 'd')\nmonkeypatch.setattr(c, '_e', 2)\nmock.patch.object(c, 'f')\n"
            "hasattr(c, 'g')\nc.__name__\nprint(c)\ngetattr(c.a, 'h')\n"
            "e.handle.i\ngetattr(e, 'hooks')\nverity_vllm.base.settings\nverity_vllm.recorder.handle.j\nverity_vllm.LLM\nm.k\n"
            "def f(c, m=1):\n    c.l\n    return [e.n for e in c] + [m.o for _ in c]\n"
            "def g():\n    c.p = 1\n    import verity_vllm.check as m\n    return m.q\n")
    names = {("verity_vllm.dispatch.config", n) for n in ("a", "_b", "c", "d", "_e", "f", "p")}
    assert {(s.module, s.name) for s in _sites_in("x.py", text)} == names | {
        ("verity_vllm.recorder.handle", None), ("verity_vllm.dispatch.config", None), ("verity_vllm.recorder", None), ("verity_vllm.llm", None),
        ("verity_vllm.recorder.handle", "i"), ("verity_vllm.recorder.hooks", None), ("verity_vllm.base.settings", None),
        ("verity_vllm.recorder.handle", "j"), ("verity_vllm", "LLM"), ("verity_vllm.llm", "k"), ("verity_vllm.check", None),
        ("verity_vllm.check", "q")}


def test_a_name_from_outside_the_package_is_not_ours_to_annotate(tmp_path, monkeypatch):
    package = tmp_path / PACKAGE
    package.mkdir()
    (package / "a.py").write_text("from typing import Any\nfrom verity_vllm.b import f, g\nfrom verity_vllm import b\n", encoding="utf-8")
    (package / "b.py").write_text("from os import getcwd as g\ndef f(x): ...\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "PACKAGE_DIR", package)
    assert [_resolve("verity_vllm.a", n)[0] for n in ("Any", "g", "b", "f")] == ["typing.Any", "os.getcwd", "verity_vllm.b", "verity_vllm.b"]
    assert _untyped(_resolve("verity_vllm.a", "f")[1], method=False) == ["x", "return"]
