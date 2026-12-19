"""The circuit library's Definitions as a snapshot (each id's module, a hash of its body, its pins), and the difference of two.

    python tools/move/definitions.py snapshot OUT.json
    python tools/move/definitions.py compare BEFORE.json AFTER.json [--only removed|module ...]

Unlike the other tools here it imports the library, so it runs in the workspace's environment.  A Definition's body hash
covers its callables (a composite's signature, body, refusal and ports, a primitive's evaluator and types): their source,
every global and closure value they read, an attribute read off a module resolved to the value it names (so a move keeps
the hash), and the library helpers they call, recursively.  ``compare`` prints only what differs and, with ``--only``,
exits 1 on a difference of any other kind: ``--only removed`` certifies a deletion, ``--only module`` a pure move."""
from __future__ import annotations

import argparse
import dis
import hashlib
import inspect
import json
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
LIBRARY = REPO / "library" / "circuits"
KINDS = ("removed", "added", "module", "body", "pins")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


class _Hasher:
    def __init__(self) -> None:
        self.memo: dict[int, str] = {}

    def value(self, v: Any, depth: int = 0) -> str:
        from verity.circuits.defs import FunctionDefinition

        if depth > 6:
            return f"<{type(v).__name__}>"
        if isinstance(v, FunctionDefinition):
            return f"def:{v.id}"
        if isinstance(v, types.ModuleType):
            return "module"
        if isinstance(v, (types.FunctionType, types.MethodType)):
            return self.function(v)
        if isinstance(v, type):
            return f"class:{v.__qualname__}"
        if v is None or isinstance(v, (bool, int, float, complex, str, bytes)):
            return repr(v)
        if isinstance(v, (tuple, list, frozenset, set)):
            items = sorted(self.value(x, depth + 1) for x in v) if isinstance(v, (set, frozenset)) else \
                [self.value(x, depth + 1) for x in v]
            return f"{type(v).__name__}({','.join(items)})"
        if isinstance(v, dict):
            return "{" + ",".join(sorted(f"{self.value(k, depth + 1)}:{self.value(x, depth + 1)}" for k, x in v.items())) + "}"
        if hasattr(v, "tobytes") and hasattr(v, "dtype"):
            return f"array:{v.dtype}:{getattr(v, 'shape', '')}:{hashlib.sha256(v.tobytes()).hexdigest()[:24]}"
        if callable(v) and hasattr(v, "__qualname__"):
            return f"callable:{v.__qualname__}"
        text = repr(v)
        return f"{type(v).__qualname__}:{_sha(text) if ' at 0x' not in text else ''}"

    def function(self, fn: Any) -> str:
        fn = inspect.unwrap(getattr(fn, "__func__", fn))
        if not isinstance(fn, types.FunctionType):
            return self.value(fn)
        if id(fn) in self.memo:
            return self.memo[id(fn)]
        self.memo[id(fn)] = f"fn:{fn.__qualname__}:<cycle>"
        # a factory's function outside the library (Verity's) is named, not read: what the library hands it is in its closure
        if (fn.__module__ or "").startswith("op_circuits"):
            try:
                source = textwrap.dedent(inspect.getsource(fn))
            except (OSError, TypeError):
                source = fn.__code__.co_code.hex()
            reads = self.reads(fn)
        else:
            source, reads = "", []
        cells = [self.value(c.cell_contents, 1) for c in fn.__closure__ or () if _filled(c)]
        defaults = self.value(fn.__defaults__ or (), 1)
        self.memo[id(fn)] = f"fn:{fn.__qualname__}:{_sha(json.dumps([source, reads, cells, defaults]))}"
        return self.memo[id(fn)]

    def reads(self, fn: types.FunctionType) -> list[str]:
        """Each global ``fn``'s code (its nested code too) reads, as ``name[.attr...]=value``: a module's attribute chain is
        followed to the value it names."""
        out: set[str] = set()
        codes = [fn.__code__]
        while codes:
            code = codes.pop()
            codes += [c for c in code.co_consts if isinstance(c, types.CodeType)]
            ins = list(dis.get_instructions(code))
            for i, x in enumerate(ins):
                if x.opname not in ("LOAD_GLOBAL", "LOAD_NAME"):
                    continue
                name = x.argval
                if name in fn.__globals__:
                    v = fn.__globals__[name]
                elif hasattr(__builtins__, name) or (isinstance(__builtins__, dict) and name in __builtins__):
                    out.add(f"{name}=builtin")
                    continue
                else:
                    out.add(f"{name}=<unbound>")
                    continue
                path = name
                for y in ins[i + 1:]:
                    if not isinstance(v, types.ModuleType) or y.opname not in ("LOAD_ATTR", "LOAD_METHOD"):
                        break
                    path, v = f"{path}.{y.argval}", getattr(v, y.argval, "<missing>")
                out.add(f"{path}={self.value(v)}")
        return sorted(out)

    def definition(self, d: Any) -> str:
        from verity.circuits.defs import PrimitiveDefinition

        if isinstance(d, PrimitiveDefinition):
            parts = ["primitive", self.value(d.params), repr(d.ret), self.function(d.evaluate), self.value(d.tables)]
        else:
            parts = ["composite", self.value(d.statics)] + [self.value(getattr(d, a)) for a in ("signature", "body", "refuse",
                                                                                                    "ports")]
        return _sha(json.dumps(parts))


def _filled(cell: Any) -> bool:
    try:
        _ = cell.cell_contents
    except ValueError:
        return False
    return True


def _library() -> dict[str, tuple[Any, str]]:
    """Every Definition the library registers, by id, with the library module that registered it (the first frame of
    the registration under ``op_circuits``), or its body's module."""
    from verity.circuits import defs as D

    origin: dict[str, str] = {}
    add = D.DefinitionTable.add

    def recording(self: Any, d: Any) -> Any:
        if d.id not in self.defs:
            for frame in inspect.stack(0)[1:]:
                if frame.frame.f_globals.get("__name__", "").startswith("op_circuits"):
                    origin[d.id] = frame.frame.f_globals["__name__"]
                    break
        return add(self, d)

    D.DefinitionTable.add = recording  # type: ignore[method-assign]
    try:
        from op_circuits.registry import catalog

        catalog.load("ops")
        core = set(D.REGISTRY.defs)
        registry, errors = catalog.load("registry")
        if errors:
            raise SystemExit(f"the registry doesn't load: {errors}")
    finally:
        D.DefinitionTable.add = add  # type: ignore[method-assign]
    out = {}
    for fid, d in registry.defs.items():
        if fid not in core:
            fn = getattr(d, "body", None) or getattr(d, "evaluate", None)
            out[fid] = (d, origin.get(fid) or getattr(inspect.unwrap(fn), "__module__", "?"))
    return out


def snapshot() -> dict[str, Any]:
    from circuit_check import sidecars as SC

    hasher = _Hasher()
    library = _library()
    rows: dict[str, dict[str, Any]] = {fid: {"module": module, "body": hasher.definition(d), "pins": {}}
                                       for fid, (d, module) in sorted(library.items())}
    orphans: dict[str, str] = {}
    for kind, entries in SC.load_pins().items():
        for key, v in entries.items():
            where = SC.pin_file(kind, key)
            fid = key if key in rows else key.split("{", 1)[0]
            pin = _sha(json.dumps(v, sort_keys=True))
            if fid in rows:
                rows[fid]["pins"][f"{kind} {key}"] = pin
            elif LIBRARY in Path(where).resolve().parents:
                orphans[f"{kind} {key}"] = pin
    return {"definitions": rows, "pins": dict(sorted(orphans.items()))}


def compare(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, str]]:
    """(kind, line) for each difference, kind one of `KINDS`."""
    out: list[tuple[str, str]] = []
    da, db = a["definitions"], b["definitions"]
    for fid in sorted(da.keys() | db.keys()):
        if fid not in db:
            out.append(("removed", f"- {fid} ({da[fid]['module']}, {len(da[fid]['pins'])} pins)"))
        elif fid not in da:
            out.append(("added", f"+ {fid} ({db[fid]['module']})"))
        else:
            x, y = da[fid], db[fid]
            if x["module"] != y["module"]:
                out.append(("module", f"~ {fid} module {x['module']} -> {y['module']}"))
            if x["body"] != y["body"]:
                out.append(("body", f"~ {fid} body"))
            for pin in sorted(x["pins"].keys() | y["pins"].keys()):
                if x["pins"].get(pin) != y["pins"].get(pin):
                    out.append(("pins", f"~ {fid} pin {pin}: {x['pins'].get(pin)} -> {y['pins'].get(pin)}"))
    for pin in sorted(a["pins"].keys() | b["pins"].keys()):
        if a["pins"].get(pin) != b["pins"].get(pin):
            out.append(("removed" if pin not in b["pins"] else "pins", f"~ pin {pin}: {a['pins'].get(pin)} -> {b['pins'].get(pin)}"))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("out", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    c.add_argument("--only", nargs="+", choices=KINDS, default=None,
                   help="the kinds of difference allowed: exit 1 on any other (removed: a pin removed with its Definition too)")
    args = p.parse_args(argv)
    if args.cmd == "snapshot":
        got = snapshot()
        args.out.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
        print(f"{len(got['definitions'])} Definitions, {sum(len(r['pins']) for r in got['definitions'].values())} pins, "
              f"{len(got['pins'])} other library pins -> {args.out}")
        return 0
    diffs = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    for _kind, line in diffs:
        print(line)
    counts = {k: sum(1 for kind, _ in diffs if kind == k) for k in KINDS}
    print("differences: " + ", ".join(f"{k} {n}" for k, n in counts.items() if n) if diffs else "no differences")
    bad = [k for k, n in counts.items() if n and args.only is not None and k not in args.only]
    if bad:
        print(f"not allowed by --only {' '.join(args.only)}: {', '.join(bad)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
