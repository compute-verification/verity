"""Two Definitions' Flock lowerings compared: each lowered whole (`verity_flock.ir_lower.lower`) to a flat gf2 circuit, then its
AND count and its circuit-type digest, circuit-check's pinned ``type`` (`circuit_check.checks.lowering_type`), which reads no name.

    python tests/library/circuits/lowering_compare.py 'SiluMul_v4{I=8}' 'GatedActivation_v1{width=8,activation="silu",routine="cuda_expf",gated=True,quantization=None}'

A target is ``Name_vN`` with its statics in braces, each a Python literal or a registered id, or ``sigma:target`` (also
``sigma(target)``): a word Definition on bits, each Call the Boolean version of its Definition and, where it has none, that
Definition lifted likewise (`sigma`).  With one target it prints that target's lowering.  Exit 0 when the two digests are
equal.
"""
from __future__ import annotations

import ast
import re
import resource
import sys
import time
from dataclasses import dataclass
from typing import Any

_TARGET = re.compile(r"^(?P<id>[A-Za-z0-9_]+_v\d+)(?:\{(?P<statics>.*)\})?$")


@dataclass(frozen=True)
class Lowering:
    target: str
    ands: int
    type: str
    seconds: float


def registry():
    """Every registered Definition: the old catalog's and the operations'."""
    from op_circuits.registry import catalog

    import operations.catalog

    table, errors = catalog.load()
    operations.catalog.load()
    if errors:
        raise RuntimeError("; ".join(errors))
    return table


def _split(statics: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in statics:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return [s for s in [*out, cur] if s.strip()]


def _value(text: str, table) -> Any:
    text = text.strip()
    if re.fullmatch(r"[A-Za-z0-9_]+_v\d+", text):
        return table.resolve(text)
    return ast.literal_eval(text)


def sigma(fn: Any, memo: dict | None = None) -> Any:
    """The word Definition ``fn`` on bits: each Call the Boolean version of its Definition, and a composite that has none
    lifted the same way, once per descriptor id."""
    from verity.circuits import boolean as BL
    from verity.circuits.defs import CompositeDefinition, bind
    from verity.circuits.codec import descriptor_id
    from verity.circuits.ops.boolean.versions import NoBooleanVersion, boolean_version, lift

    memo = {} if memo is None else memo
    fn = bind(fn) if isinstance(fn, CompositeDefinition) else fn

    def callee(f: Any) -> Any:
        if BL.is_boolean(f):
            return None
        try:
            boolean_version(f)
            return None
        except NoBooleanVersion:
            if not hasattr(f, "body"):
                raise
        fid = descriptor_id(f)
        if fid not in memo:
            memo[fid] = lift(f, callee)
        return memo[fid]

    return lift(fn, callee)


def parse(spec: str, table=None) -> Any:
    """The Definition ``spec`` names, bound at its statics, or its σ."""
    from verity.circuits.defs import bind

    table = table or registry()
    spec = spec.replace(" ", "")
    if spec.startswith("sigma:"):
        return sigma(parse(spec.removeprefix("sigma:"), table))
    if spec.startswith("sigma(") and spec.endswith(")"):
        return sigma(parse(spec[6:-1], table))
    m = _TARGET.match(spec)
    if not m:
        raise ValueError(f"{spec!r}: a target is Name_vN or Name_vN{{K=V,...}}")
    d = table.resolve(m["id"])
    if d is None:
        raise KeyError(f"{m['id']}: not registered")
    if m["statics"] is None:
        return bind(d) if getattr(d, "statics", ()) == () and hasattr(d, "body") else d
    kw = dict(kv.split("=", 1) for kv in _split(m["statics"]))
    return bind(d, **{k.strip(): _value(v, table) for k, v in kw.items()})


def lower(target: Any, label: str = "") -> Lowering:
    """``target``'s whole lowering: its AND count and circuit-type digest."""
    from circuit_check.checks import lowering_type
    from verity.circuits.evaluation.reference import resolve
    from verity_flock import gf2
    from verity_flock import ir_lower as IL

    t0 = time.perf_counter()
    t = resolve(target)
    params = t.signature()[0] if hasattr(t, "signature") else t.params
    widths = [w for _n, pt in params for w in pt.leaf_widths()]
    C = gf2.Circuit()
    outs = IL.lower(C, t, [C.input(f"in{j}", w) for j, w in enumerate(widths)])
    for k, o in enumerate(outs):
        C.output(f"out{k}", o)
    return Lowering(label or t.id, C.counts()["ands"], lowering_type(C), time.perf_counter() - t0)


def compare(old: str, new: str) -> tuple[Lowering, Lowering]:
    table = registry()
    return lower(parse(old, table), old), lower(parse(new, table), new)


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print(__doc__)
        return 2
    table = registry()
    got = [lower(parse(a, table), a) for a in argv]
    for g in got:
        print(f"{g.target}: and={g.ands} type={g.type[:32]} ({g.seconds:.1f}s)")
    print(f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")
    if len(got) == 2:
        same = got[0].type == got[1].type
        print("same" if same else "different")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
