"""A folded Call evaluated on its captured operands and held to the capture's output snapshots.

A Call's operand is the snapshot of its view taken before the Call ran, else its provenance (`operand`); a producer's words
are its output view's snapshot, the last before another Call writes its allocation (`producer_words`); a Call's returns
are held to its output snapshots, a late write to the first later one that holds it (`call_twin`).
"""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from verity.circuits.defs import PrimitiveDefinition, bind
from verity.circuits.evaluation.reference import evaluate_region
from verity.circuits.program import Program
from verity.circuits.types import Array

from verity_vllm.replay.events import ViewDesc
from verity_vllm.replay.fold.views import rows_view
from verity_vllm.replay.values import component_ranges, in_place

__all__ = ["ROWS", "ROWS_OVER", "alone", "ascending_runs", "call_twin", "constant_words", "embedding_operands", "evaluate_call", "gemm_rows",
           "gemm_rows_twin", "later_snapshots", "operand", "operands", "producer_words", "write_events"]

#: a one-row GEMM of more output rows is evaluated on a sample of this many rows, beside its argmax row
ROWS_OVER, ROWS = 16384, 256

_CONSTANTS: dict[str, np.ndarray] = {}


def constant_words(spec: Any) -> np.ndarray:
    """The returns of a Definition without parameters (a ``Const32`` Call, which the capture has no snapshot of)."""
    if spec.id not in _CONSTANTS and isinstance(spec, PrimitiveDefinition):
        _CONSTANTS[spec.id] = np.array([spec.evaluate()], dtype=np.uint64)
    if spec.id not in _CONSTANTS:
        C = Program(spec).circuit
        t: dict[int, int] = {}
        evaluate_region(C, C.region(0, C.size), t)
        _CONSTANTS[spec.id] = np.array([t[g] for g in C.root_outputs()], dtype=np.uint64)
    return _CONSTANTS[spec.id]


def producer_words(m: dict | None, store: Any, lo: int, hi: int, idx: int,
                   writes: dict[int, list[int]] | None = None) -> np.ndarray:
    """Return leaves [lo, hi) of the Call ``m`` from its output snapshots, its views aligned to its trailing return components
    (as `call_twin`); a Call without parameters is evaluated. With ``writes`` (`write_events`), each view is read from its
    allocation's last snapshot before the next Call writes it (what a reader without its own snapshot read: the DSA top-k's
    logits), else from the one at the Call's event."""
    if m is None:
        raise LookupError(f"node {idx} has no instance record")
    comps, views = component_ranges(m), m["output_views"]
    spec = m["_spec"]
    if not spec.signature()[0]:
        return constant_words(spec)[lo:hi]
    first = len(comps) - len(views)
    out = []
    for k, (clo, chi) in enumerate(comps):
        if chi <= lo or clo >= hi:
            continue
        view = views[k - first] if k >= first else None
        if view is None:
            raise LookupError(f"node {idx} ({m['name']}) component {k}: no output view")
        later = later_snapshots(store, view, m["event"], writes) if writes is not None else []
        s = later[-1] if later else store.find(view, at=m["event"])
        if s is None:
            raise LookupError(f"node {idx} ({m['name']}): no snapshot of event {m['event']} covers {view!r}")
        out.append(store.extract(s, view)[max(lo, clo) - clo:min(hi, chi) - clo])
    w = np.concatenate(out) if out else np.zeros(0, np.uint64)
    if w.size != hi - lo:
        raise LookupError(f"node {idx}: leaves [{lo}, {hi}) outside its outputs")
    return w


def operand(res: Any, store: Any, vals: Any, m: dict, k: int, first: str = "snapshot") -> np.ndarray:
    """Operand ``k``'s words from one of two sources, ``first`` and the other as fallback: the operand view's snapshot the
    capture took at the Call (the latest before it, for an in-place Call; of an operand of pieces, each piece's, and of rows
    gathered off one run, each run's), or provenance (weights, prompt, the producing Call's output snapshot). Neither is right
    everywhere: a producer's snapshot at its own event can predate its write (the router's
    logits, which the gate GEMM writes later), so only the reader's snapshot holds them; a view's latest snapshot can predate
    its producer's write."""
    a = res.body.nodes[m["node"]].args[k]
    view = m["operand_views"][k] if k < len(m["operand_views"]) else None

    def read(v: Any) -> np.ndarray:
        s = store.find(v, before=m["event"] if in_place(m) else m["event"] + 1)
        if s is None:
            raise LookupError(f"operand {k}: no snapshot of {v!r} before event {m['event']}")
        return np.asarray(store.extract(s, v)).astype(np.uint64)

    def snap() -> np.ndarray:
        pieces, rows = m.get("operand_pieces", {}).get(k), m.get("gathered_rows", {}).get(k)
        if pieces is not None:      # each piece its view's snapshot, or its constant's copies
            return np.concatenate([read(p) if isinstance(p, ViewDesc) else np.full(int(p.count), int(p.bits), np.uint64)
                                   for p in pieces] or [np.zeros(0, np.uint64)])
        if rows is not None:        # the table's gathered rows, a run of them a read
            return np.concatenate([read(rows_view(view, lo, hi)) for lo, hi in ascending_runs(rows)] or [np.zeros(0, np.uint64)])
        if view is None or view.numel != a.refs.count:
            raise LookupError(f"operand {k}: no snapshot view")
        return read(view)

    def prov() -> np.ndarray:
        return vals.of_refs(a.refs)

    a_, b_ = (snap, prov) if first == "snapshot" else (prov, snap)
    try:
        w = a_()
    except LookupError:
        w = b_()
    return np.asarray(w).astype(np.uint64)


def ascending_runs(rows: Any) -> list[tuple[int, int]]:
    """``rows`` in their order as runs [lo, hi) of consecutive ascending indices."""
    out: list[list[int]] = []
    for r in rows:
        if out and out[-1][1] == r:
            out[-1][1] = r + 1
        else:
            out.append([int(r), int(r) + 1])
    return [(lo, hi) for lo, hi in out]


def operands(res: Any, store: Any, vals: Any, m: dict, first: str = "snapshot") -> list[np.ndarray]:
    """Each operand's words (`operand`)."""
    return [operand(res, store, vals, m, k, first) for k in range(len(res.body.nodes[m["node"]].args))]


def embedding_operands(store: Any, m: dict, tok: np.ndarray) -> tuple[Any, list[np.ndarray]]:
    """An ``Embedding_v1{V,H}`` Call as ``Embedding_v1{V=1,H}`` on its token's row alone, read from the table's snapshot
    through the row's view: the same returns, without reading the V-row table."""
    spec = m["_spec"]
    view = m["operand_views"][1] if len(m["operand_views"]) > 1 else None
    if view is None or len(view.shape) != 2:
        raise LookupError("the embedding table has no two-dimensional operand view")
    t = int(tok.reshape(-1)[0])
    if not 0 <= t < view.shape[0]:
        raise LookupError(f"token {t} outside the table's {view.shape[0]} rows")
    row = dataclasses.replace(view, offset=view.offset + t * view.strides[0], shape=view.shape[1:], strides=view.strides[1:])
    s = store.find(row, before=m["event"] + 1)
    if s is None:
        raise LookupError(f"no snapshot of the table's row {t} before event {m['event']}")
    return bind(spec.defn, V=1, H=spec.statics["H"]), [np.zeros(1, np.uint64), store.extract(s, row).astype(np.uint64)]


def gemm_rows(spec: Any) -> bool:
    """Whether ``spec`` is a GEMM of one input row, ``(x: K words, w: N x K words) -> N words``: each output row reads only x
    and its own row of w, so a sample of its output rows is evaluated as the same Definition at that N (`gemm_rows_twin`)."""
    params, ret = spec.signature()
    if len(params) != 2 or not all(isinstance(t, Array) for _, t in params) or not isinstance(ret, Array) \
            or "N" not in spec.bindings:
        return False
    (_, x), (_, w) = params
    return isinstance(w.elem, Array) and w.elem == x and w.n == ret.n == spec.bindings["N"]


def gemm_rows_twin(store: Any, m: dict, x: np.ndarray, sample: int, seed: int, evaluate: Any = None) -> dict:
    """A `gemm_rows` Call evaluated on ``sample`` rows a generator seeded ``seed`` picks and, where the capture holds that
    row of w, on its captured output's argmax row, each output row from its own row of w's snapshot, and held to the
    captured output at those rows (``rows``). ``evaluate`` stands in for `evaluate_batch`."""
    if evaluate is None:
        from verity.circuits.evaluation import evaluate_batch as evaluate
    spec = m["_spec"]
    N = spec.bindings["N"]
    out, wv = m["output_views"][-1], m["operand_views"][1]
    s = store.find(out, at=m["event"])
    if s is None or wv is None or len(wv.shape) != 2:
        return {"compared": 0, "agree": None, "why": "no output snapshot or no two-dimensional weight view"}
    want = store.extract(s, out).astype(np.uint64)
    top = int(np.argmax(_ordered(want, out.dtype)))
    sampled = set(np.random.default_rng(seed).choice(N, min(sample, N), replace=False).tolist())
    rows, ws = [], []
    for n in sorted({top, *sampled}):
        row = dataclasses.replace(wv, offset=wv.offset + n * wv.strides[0], shape=wv.shape[1:], strides=wv.strides[1:])
        rs = store.find(row, before=m["event"] + 1)
        if rs is None and n not in sampled:
            continue
        if rs is None:
            raise LookupError(f"no snapshot of the weight's row {n} before event {m['event']}")
        rows.append(n)
        ws.append(store.extract(rs, row).astype(np.uint64))
    sub = bind(spec.defn, **{**spec.bindings, "N": len(rows)})
    got = np.asarray(evaluate(sub, x.reshape(1, -1), np.concatenate(ws).reshape(1, -1))).reshape(-1)
    diff = [n for n, g in zip(rows, got) if int(g) != int(want[n])]
    return {"compared": len(rows), "of": N, "agree": not diff, "first_diff": diff[:4], "rows": rows, "argmax": top}


def _ordered(words: np.ndarray, dtype: str) -> np.ndarray:
    """Float words as integers in the floats' order (NaN aside): sign-magnitude to two's complement."""
    bits = {"bfloat16": 16, "float16": 16, "float32": 32}[dtype]
    w = words.astype(np.int64)
    sign = 1 << (bits - 1)
    return np.where(w & sign, -(w & (sign - 1)), w)


def write_events(res: Any) -> dict[int, list[int]]:
    """Each allocation's writing Calls' events (an output view's), ascending."""
    if not hasattr(res, "_call_writes"):
        w: dict[int, set[int]] = {}
        for m in res.instances:
            for v in m["output_views"]:
                if v is not None:
                    w.setdefault(v.alloc, set()).add(m["event"])
        res._call_writes = {a: sorted(e) for a, e in w.items()}
    return res._call_writes


def later_snapshots(store: Any, view: Any, event: int, writes: dict[int, list[int]]) -> list:
    """The snapshots covering ``view`` after ``event`` and before the next Call that writes its allocation, in event order."""
    nxt = next((e for e in writes.get(view.alloc, []) if e > event), None)
    return [s for s in store.by_alloc.get(view.alloc, [])
            if s.event > event and (nxt is None or s.event < nxt) and store.covers(s, view)]


def call_twin(store: Any, m: dict, got: list, writes: dict[int, list[int]] | None = None) -> dict:
    """The evaluated Call's returns against the capture's output snapshots, on the returns evaluated. The capture has a view
    per kernel output; a Definition that also returns intermediates ahead of them (DeepGEMM's quantized input and scales)
    has fewer views than return components, and the views are its trailing components. Some kernels' writes land after their
    own event's snapshot (the MoE router's gate GEMM; the DSA indexer's logits, which hold them only at the top-k's event):
    with ``writes`` (`write_events`), a component that disagrees there is held to the first later snapshot of its allocation,
    before any other Call writes it, that holds it (``late``, its event)."""
    comps, views = component_ranges(m), m["output_views"]
    if len(views) > len(comps):
        return {"compared": 0, "agree": False, "why": f"{len(views)} output views for {len(comps)} return components"}
    compared, diff, held, late = 0, [], [], {}
    for k, ((clo, chi), view) in enumerate(zip(comps[len(comps) - len(views):], views), start=len(comps) - len(views)):
        if view is None:
            continue
        if view.numel != chi - clo:
            return {"compared": 0, "agree": False, "why": f"component {k}: {chi - clo} returns vs a {view.numel}-element view"}
        s = store.find(view, at=m["event"])
        if s is None:
            continue
        held.append(k)
        idx = [i for i in range(clo, chi) if got[i] is not None]

        def bad(snap, view=view, clo=clo, idx=idx):
            want = store.extract(snap, view)
            return [i for i in idx if int(got[i]) != int(want[i - clo])]
        d = bad(s)
        if d and writes is not None:
            s2 = next((x for x in later_snapshots(store, view, m["event"], writes) if not bad(x)), None)
            if s2 is not None:
                d, late[k] = [], s2.event
        compared += len(idx)
        diff += d
    if not held:
        return {"compared": 0, "agree": None, "why": "no output snapshot"}
    return {"compared": compared, "of": len(got), "components": held, "of_components": len(comps),
            "agree": (not diff) if compared else None, "first_diff": diff[:4], **({"late": late} if late else {})}


def alone(spec: Any) -> bool:
    """Whether `evaluate_call` evaluates a Call of ``spec`` on other operands than its own: an Embedding on its token's row,
    a one-row GEMM of more than `ROWS_OVER` output rows on a sample of them."""
    return spec.name == "Embedding" or bool(gemm_rows(spec) and spec.bindings["N"] > ROWS_OVER)


def evaluate_call(res: Any, store: Any, vals: Any, m: dict, writes: dict[int, list[int]], evaluate: Any = None) -> dict:
    """The Call ``m``'s Definition evaluated on its operands and held to its results (`call_twin`); an Embedding on its
    token's row (`embedding_operands`), a wide one-row GEMM on `ROWS` sampled rows (`gemm_rows_twin`). ``evaluate`` stands
    in for `evaluate_batch`."""
    if evaluate is None:
        from verity.circuits.evaluation import evaluate_batch as evaluate
    spec = m["_spec"]
    if gemm_rows(spec) and spec.bindings["N"] > ROWS_OVER:
        return gemm_rows_twin(store, m, operand(res, store, vals, m, 0), ROWS, 0, evaluate)
    if spec.name == "Embedding":
        spec, args = embedding_operands(store, m, operand(res, store, vals, m, 0))
    else:
        args = operands(res, store, vals, m)
    got = np.asarray(evaluate(spec, *[w.reshape(1, -1) for w in args])).reshape(-1)
    return call_twin(store, m, [int(x) for x in got], writes)
