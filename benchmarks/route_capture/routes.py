"""What a route capture (route_capture_plugin, run.sh) holds, read back on any machine; stdlib only.

    routes.py summary CAPTURE_DIR     # JSON: every class's steps and tokens, its step time (the gap to the next
                                      # step), its CUDA-graph dispatches, its profiled steps, and the kernels those ran
    routes.py inventory SERVER_DIR       # JSON: every recording rank's kernel selections, the log's and the top-k's
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from kernel_trace import kernels_of_trace_events, load_trace  # noqa: E402 (beside this file)


def ranks(capture: Path) -> dict[int, Path]:
    """Each recording rank's steps file."""
    return dict(sorted((int(p.name.split(".")[1].removeprefix("rank")), p) for p in capture.glob("steps.rank*.jsonl*")))


def steps(capture: Path, rank: int) -> Iterator[dict[str, Any]]:
    """The rows of one recording rank's steps file."""
    f = ranks(capture)[rank]
    with (gzip.open(f, "rt") if f.suffix == ".gz" else f.open()) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def kernels(trace: Path) -> Counter[str]:
    """A profiled step's device kernels (memcpys and memsets included) by name, with their launch counts."""
    return Counter(e.get("name", "") for e in kernels_of_trace_events(load_trace(trace)))


def summary(capture: Path, rank: int | None = None) -> dict[str, Any]:
    """Every class of one recording rank (the lowest unless ``rank`` names one), most tokens first."""
    rank = min(ranks(capture)) if rank is None else rank
    by: dict[str, dict[str, Any]] = defaultdict(lambda: {"steps": 0, "tokens": 0, "cg": Counter(), "profiled": [],
                                                         "gaps": []})
    total: Counter[str] = Counter()
    rows = list(steps(capture, rank))
    for r, after in zip(rows, [*rows[1:], None], strict=True):
        c = by[r["class"]]
        if after is not None and "t" in r and "t" in after:
            c["gaps"].append(after["t"] - r["t"])
        c["steps"] += 1
        c["tokens"] += r["tokens"]
        cg = r.get("cg") or {}
        c["cg"][f"{cg.get('cg_mode')}@{cg.get('num_tokens')}"] += 1
        if r.get("profiled"):
            c["profiled"].append(r["profiled"])
        total["steps"] += 1
        total["tokens"] += r["tokens"]
        total["prefill_tokens"] += sum(q for q, _, _ in r["prefill"])
        total["decode_tokens"] += r["decode"]
        total["prefix_hit_tokens"] += r["prefix_hit_tokens"]
    seen_in: Counter[str] = Counter()
    for k, c in by.items():
        ks: Counter[str] = Counter()
        for name in c["profiled"]:
            t = capture / "kineto" / f"rank{rank}" / name
            if t.is_file():
                ks |= kernels(t)
        c["kernels"] = dict(sorted(ks.items()))
        gaps = sorted(c.pop("gaps"))
        c["step_ms"] = gaps and {"median": round(1e3 * gaps[len(gaps) // 2], 3),
                                 "mean": round(1e3 * sum(gaps) / len(gaps), 3), "of": len(gaps)}
        seen_in.update(ks.keys())
        c["cg"] = dict(c["cg"].most_common())
    classes = sorted(by.items(), key=lambda kv: -kv[1]["tokens"])
    return {"rank": rank, **total, "classes": len(by), "profiled": sum(len(c["profiled"]) for c in by.values()),
            "kernels": len(seen_in), "kernel_classes": dict(seen_in.most_common()),
            "by_class": [{"class": k, **c} for k, c in classes]}


LOG_LINE = re.compile(r"^\((?P<proc>\w+) pid=(?P<pid>\d+)\) (?:INFO|WARNING|ERROR) \S+ \S+ \[(?P<src>[^\]]+)\] (?P<msg>.*)$")
SELECTION = re.compile(r"backend|Selected|Using |all ?reduce|SymmMem|multicast|custom|NCCL|draft|speculat|fusion|low.latency|"
                       r"cudagraph|CUDA graph|kv cache|KV cache|DeepGEMM|deep_gemm|cutlass|CUTLASS", re.IGNORECASE)
TOPK_STATS = ("rows_long", "rows_tied", "rows_bisected", "rows_refined")


def log_selections(log: Path) -> dict[str, list[str]]:
    """Each rank's distinct selection lines in a vLLM server log, in order (rank -1: the processes no line ties to a rank)."""
    rank_of: dict[str, int] = {}
    seen: dict[str, dict[str, None]] = defaultdict(dict)
    for line in log.read_text(errors="replace").splitlines():
        m = LOG_LINE.match(line)
        if not m:
            continue
        r = re.search(r"\brank=(\d+)\b", m["msg"])
        if r and m["proc"].startswith("Worker"):
            rank_of.setdefault(m["pid"], int(r[1]))
        if SELECTION.search(m["msg"]):
            seen[m["pid"]][f"[{m['src']}] {m['msg']}"] = None
    by: dict[str, list[str]] = defaultdict(list)
    for pid, msgs in seen.items():
        by[str(rank_of.get(pid, -1))].extend(msgs)
    return dict(sorted(by.items(), key=lambda kv: int(kv[0])))


def topk_steps(server: Path) -> dict[str, Any]:
    """The canonical DSA top-k's step records (dsa_topk_steps.PID.jsonl): per device, its steps, tokens and row counters."""
    by: dict[str, Counter[str]] = defaultdict(Counter)
    for f in sorted(server.glob("dsa_topk_steps.*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if "step" in r:
                c = by[r.get("device", "?")]
                c["steps"] += 1
                c["tokens"] += r.get("tokens", 0)
                c.update({k: r.get(k, 0) for k in TOPK_STATS})
    return {d: dict(c) for d, c in sorted(by.items())}


def kernel_groups(inv: dict[str, Any]) -> list[dict[str, Any]]:
    """Each module group of a model's inventory that selects a kernel or branches on a flag, with what it selects."""
    return [{k: g[k] for k in ("pattern", "type", "layers", "kernels", "flags") if g.get(k)}
            for g in inv.get("groups", []) if g.get("kernels") or g.get("flags")]


def inventory(server: Path) -> dict[str, Any]:
    """One served run's kernel inventory from its server directory: per recording rank, the engine record (runner, versions,
    attention, kernel, compilation and speculative configs), the settings and patches applied, and each module group's kernel
    selection, the draft model's too under speculative decoding; each rank's selection lines from the server log; and the
    canonical top-k's counters."""
    capture = server / "routes"
    by: dict[str, dict[str, Any]] = defaultdict(dict)
    for f in sorted(capture.glob("engine.rank*.json")):
        by[f.name.split(".")[1].removeprefix("rank")]["engine"] = json.loads(f.read_text())
    for f in sorted(capture.glob("inventory.rank*.json")):
        inv = json.loads(f.read_text())
        r = by[f.name.split(".")[1].removeprefix("rank")]
        r["selections"], r["applied"], r["module_types"] = inv.get("selections"), inv.get("applied"), inv.get("module_types")
        r["kernels"] = kernel_groups(inv)
        if inv.get("drafter"):
            r["drafter"] = {"module_types": inv["drafter"].get("module_types"), "kernels": kernel_groups(inv["drafter"])}
    log = server / "server.log"
    return {"ranks": dict(sorted(by.items(), key=lambda kv: int(kv[0]))),
            "log_selections": log_selections(log) if log.is_file() else None,
            "dsa_topk": topk_steps(server)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="every class's steps, tokens, dispatches and kernels")
    s.add_argument("capture", type=Path)
    s.add_argument("--rank", type=int)
    i = sub.add_parser("inventory", help="every recording rank's kernel selections, the server log's and the top-k's")
    i.add_argument("server", type=Path, help="an arm's server directory (server.log, routes/, dsa_topk_steps.*.jsonl)")
    a = ap.parse_args(argv)
    json.dump(summary(a.capture, a.rank) if a.cmd == "summary" else inventory(a.server), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
