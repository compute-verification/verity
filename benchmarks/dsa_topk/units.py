"""`stress.py units`: each pass's device time a call at decode or prefill shapes, in the lines `table` reads,
and the run's result. Needs no torch: `stress.py` hands it a timer."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

KIND = "dsa-topk-units/v1"
#: `dsa_topk.MODES`' passes by the names `table` reads
PASSES = {"canonical-bisect": "present", "canonical-refine": "cut", "canonical": "sorted"}
#: the canonical selectors (``canonical-ext``) by the name `table` reads, timed where a build is given: they
#: replace the selector, so they keep no row counters and reach no fallback
EXT = ("canonical-ext", "ext")
#: by shape set: the rows and the longest row's keys timed, the values' distributions, and the one the forced
#: failures are planted on
SHAPES = {
    "decode": ((6, 12, 24), (20000, 40000, 70000, 100000, 131072),
               ("randn", "bf16", "indexer", "indexer_pos", "shift8", "shift32")),
    "prefill": ((2048, 4096, 8192), (16384, 32768), ("randn", "bf16", "shift8", "shift32")),
}
FORCED_ON, FORCED = "shift32", ("missed", "overflow")

#: (values, rows, keys, forced or None) -> a line's timed fields: unforced, ``fast_us`` and for each pass ``ok``,
#: ``us``, ``added_us`` and ``per_call``; forced, ``copy_us`` and for each pass ``ok``, ``one_call`` and ``us``
Timer = Callable[[str, int, int, "str | None"], dict]


def lines(shapes: str, timer: Timer) -> list[dict]:
    rows, keys, values = SHAPES[shapes]
    out = []
    for v in values:
        for r in rows:
            for n in keys:
                for how in (None, *FORCED) if v == FORCED_ON else (None,):
                    head = {"dist": v} if how is None else {"forced": how}
                    out.append({**head, "rows": r, "keys": n, **timer(v, r, n, how)})
                    print(json.dumps(out[-1]), flush=True)
    return out


def table(path: Path) -> dict:
    """Each timed pass's device time a call over the fast kernel's, in µs, by (rows, keys): ``base`` where no row failed
    and ``failed`` where every row failed, less ``base``, each (lo, hi); refused without the present pass and where a
    pass has times of one kind only."""
    out = _timed(path)
    if "present" not in out:
        raise SystemExit(f"{path}: no present times with and without a failed row")
    if half := [p for p in _timed(path, partial=True) if p not in out]:
        raise SystemExit(f"{path}: {', '.join(half)} times of one kind only, with no failed row or with every row failed")
    return out


def _timed(path: Path, partial: bool = False) -> dict:
    base: dict = {p: {} for p in (*PASSES.values(), EXT[1])}
    whole: dict = {p: {} for p in base}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "error" in r:
            continue
        shape = (r.get("rows"), r.get("keys"))
        if "dist" in r:
            for p in (p for p in base if p in r):
                c = r[p]["per_call"]
                if not any(c.get(k) for k in ("rows_bisected", "rows_refined", "rows_flagged")):
                    base[p].setdefault(shape, []).append(r[p]["added_us"])
        elif r.get("forced") in FORCED:
            for p in (p for p in whole if p in r):
                whole[p].setdefault(shape, []).append(r[p]["us"])
    out = {}
    for p in base:
        b = {s: (min(v), max(v)) for s, v in base[p].items()}
        f = {s: (max(0.0, min(v) - b[s][1]), max(v) - b[s][0]) for s, v in whole[p].items() if s in b}
        if (b and f) or (partial and (base[p] or whole[p])):
            out[p] = {"base": b, "failed": f}
    return out


def problems(path: Path, shapes: str) -> list[str]:
    """What keeps `path` from pricing every shape of `shapes`, by `table` itself; a pass whose output is not
    `reference_rows`', whose counters count no row longer than k (every row timed is) and a forced line whose pass
    reached no fallback are each one."""
    try:
        timed = table(path)
    except SystemExit as ex:
        return [str(ex)]
    rows, keys, _ = SHAPES[shapes]
    want = {(r, n) for r in rows for n in keys}
    out = [f"{p}: no times" for p in PASSES.values() if p not in timed]
    out += [f"{p} {part}: no time at {sorted(want - set(t[part]))}"
            for p, t in timed.items() for part in ("base", "failed") if want - set(t[part])]
    for r in map(json.loads, path.read_text().splitlines()):
        what = f"{r.get('forced') or r.get('dist')} at {r['rows']} x {r['keys']}"
        if EXT[1] in r and not r[EXT[1]]["ok"]:
            out.append(f"{EXT[1]} {what}: not reference_rows'")
        for p in PASSES.values():
            if not r[p]["ok"]:
                out.append(f"{p} {what}: not reference_rows'")
            if not r[p].get("per_call", r[p].get("one_call", {})).get("rows_long"):
                out.append(f"{p} {what}: its counters count no row longer than k")
            if "forced" in r and not (r[p]["one_call"].get("rows_bisected") or r[p]["one_call"].get("rows_refined")):
                out.append(f"{p} {what}: no row reached the fallback")
    return out


def write(out: Path, result: Path, shapes: str, timed: list[dict], device: str) -> bool:
    """Write `out`/units.jsonl and `result`, validation passed only where `problems` finds none."""
    out.mkdir(parents=True, exist_ok=True)
    result = result.resolve()
    f = out / "units.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in timed))
    bad = problems(f, shapes)
    rows, keys, values = SHAPES[shapes]
    rel = os.path.relpath(f, result.parent)
    passes = {**PASSES, **(dict([EXT]) if timed and EXT[1] in timed[0] else {})}
    detail = (f"{len(timed)} lines at {shapes} shapes, rows {rows} over keys {keys}, the passes "
              f"({', '.join(f'{m} as {p}' for m, p in passes.items())}) on random values ({', '.join(values)}) and "
              f"on forced failures ({', '.join(FORCED)}) planted on {FORCED_ON}: "
              + ("; ".join(bad) if bad else "table reads every shape"))
    result.write_text(json.dumps({
        "schema": "research/result/v0.1", "kind": KIND, "run_id": result.parent.name,
        "workload_fingerprint": {"benchmark": "dsa_topk", "mode": "units", "shapes": shapes, "device": device},
        "measurements": [], "measurement_files": [rel], "artifacts": [rel],
        "validation": {"status": "failed" if bad else "passed", "checker": "stress.py units (table)",
                       "detail": detail, "evidence": [rel]}}, indent=1) + "\n")
    print(detail, flush=True)
    return not bad
