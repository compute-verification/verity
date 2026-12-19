"""What share of the honest developer's GPU effort stays useful work under a PoUW scheme: one model layer's linears
timed by the PoUW harness as the fastest stock kernel and as the scheme's arm, with a stock kernel against its own twin
as the control, each traced pass's busy SM-time read from Nsight Systems' "SMs Active" metric."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, commit, digests, machine

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
HARNESS = ROOT / "benchmarks/pouw/harness"


@dataclass(frozen=True)
class Scheme:
    """A scheme's arm in the PoUW harness (``module:Class`` under ``path``, as ``bench.py --arm`` and ``--arm-path``
    take them) and the stock scaling its useful output matches, which its stock arm and the control are timed in."""

    arm: str
    path: str
    family: str


SCHEMES = {"pearl-plus": Scheme("overhead_arm:PearlPlus", "benchmarks/pouw/pearl_c_sm90", "fp8-e4m3-rowwise")}
NEEDS = ("an sm_90 card (H100 or H200) visible to nvidia-smi, Nsight Systems (nsys) and the CUDA toolkit on PATH, the "
         "harness's libpouw_harness.so built, and the scheme's cubin (--cubin)")
CUBIN = "VERITY_BENCH_CUBIN"
NSYS = ("profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--gpu-metrics-devices=cuda-visible",
        "--gpu-metrics-frequency=10000", "--capture-range=cudaProfilerApi", "--capture-range-end=repeat",
        "--force-overwrite=true")


@dataclass(frozen=True)
class Traced:
    """The harness's result (``bench.py --traced --twins``, with ``verify.py``'s ``verification``), each traced
    item's busy SM-time by its range text ``item <index in traced_items>``, and the binaries the run loaded."""

    result: Mapping[str, Any]
    busy: Mapping[str, Mapping[str, Any]]
    binaries: Mapping[str, str]


def traced(scheme: Scheme, p: Mapping[str, Parameter], out: Path) -> Traced:
    """The one seam that needs the GPU: the harness under nsys, each report's busy SM-time, then the arm's verifier."""
    if not (shutil.which("nvidia-smi") and shutil.which("nsys")) or not p["cubin"]:
        raise Refused(f"pouw needs {NEEDS}")
    from verity_bench import nsys

    nsys_out, passes = out / "nsys", out.parent / f"{out.name}-passes"
    nsys_out.mkdir(parents=True, exist_ok=True)
    passes.mkdir(mode=0o700, parents=True, exist_ok=True)
    bench_json = out / "bench.json"
    argv = ["nsys", *NSYS, "-o", str(nsys_out / "prof"), sys.executable, str(HARNESS / "bench.py"), "--gpu",
            str(p["gpu"]), "--pod", "--shapes", *str(p["shapes"]).split(","), "--families", scheme.family,
            "--reps", str(p["reps"]), "--methods", "graph", "burst", "--decode-method", "independent", "--traced",
            "--twins", "--arm", scheme.arm, "--arm-path", str(ROOT / scheme.path), "--out", str(bench_json),
            "--passes", str(passes)]
    with (out / "bench.log").open("w") as log:
        subprocess.run(argv, env={**os.environ, CUBIN: str(p["cubin"])}, stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    busy: dict[str, Mapping[str, Any]] = {}
    for report in sorted(nsys_out.glob("prof*.nsys-rep")):
        sqlite = report.with_suffix(".sqlite")
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(sqlite),
                        str(report)], check=True, capture_output=True)
        busy |= nsys.report(sqlite, _Card(sms(int(p["gpu"]))), "item ")["busy"]
    with (out / "verify.log").open("w") as log:
        subprocess.run([sys.executable, str(HARNESS / "verify.py"), str(bench_json), "--every-row", "--no-ledger",
                        "--run-id", out.name, "--commit", commit()[0]], stdout=log, stderr=subprocess.STDOUT,
                       check=False)
    return Traced(json.loads(bench_json.read_text()), busy, digests([*Path(p["cubin"]).parent.glob("*.cubin"),
                                                                     *HARNESS.rglob("*.so")]))


@dataclass(frozen=True)
class _Card:
    sms: int


def sms(index: int) -> int:
    """The SM count stated by the card file of GPU ``index`` as nvidia-smi names it."""
    from verity.site.device import gpu_card_reporting

    card = gpu_card_reporting(machine().gpus[index], directory=ROOT / "calibration/hardware/cards")
    return int(card["sm"]["count"]["value"])


Rep = dict[int, float]


def sides(result: Mapping[str, Any], busy: Mapping[str, Mapping[str, Any]], family: str,
          shapes: Sequence[str]) -> dict[str, Rep]:
    """Each side's busy SM-seconds a call, summed over ``shapes``, by repetition: ``stock``, each shape's fastest
    ``family`` kernel by the timed pass's graph median; ``arm``, the scheme's call; ``twin`` and ``original``, the
    control's kernel twice. A repetition is kept only where every shape has it on every side."""
    cost: dict[tuple, dict[int, float]] = {}
    for i, item in enumerate(result.get("traced_items") or []):
        sm_ns = (busy.get(f"item {i}") or {}).get("sm_ns")
        if sm_ns is not None:
            cost.setdefault(tuple(item["key"]), {})[item["rep"]] = sm_ns * 1e-9 / item["burst"]
    graph: dict[tuple, list[float]] = {}
    for item in result.get("items") or []:
        if item["method"] == "graph":
            graph.setdefault(tuple(item["key"]), []).append(item["ms_per_call"])
    arm = next(iter(result.get("arms") or {}), None)
    keys: dict[str, list[tuple]] = {"stock": [], "arm": [], "twin": [], "original": []}
    missing = []
    for shape in shapes:
        timed = sorted(k for k in graph if k[:3] == ("baseline", shape, family) and k in cost)
        twin = next((k for k in sorted(cost) if k[:3] == ("twin", shape, family) and ("baseline", *k[1:]) in cost), None)
        chosen = {"stock": min(timed, key=lambda k: (statistics.median(graph[k]), k)) if timed else None,
                  "arm": ("arm", shape, arm, "hash") if ("arm", shape, arm, "hash") in cost else None,
                  "twin": twin, "original": ("baseline", *twin[1:]) if twin else None}
        for side, key in chosen.items():
            if key is None:
                missing.append(f"{shape}: no traced {side}")
            else:
                keys[side].append(key)
    if missing:
        raise RuntimeError(f"the harness's run lacks a side: {'; '.join(missing)}")
    reps = set.intersection(*(set(cost[k]) for ks in keys.values() for k in ks))
    return {side: {r: sum(cost[k][r] for k in ks) for r in sorted(reps)} for side, ks in keys.items()}


def useful(s: Mapping[str, Rep]) -> list[float]:
    """Useful work's share of the arm's GPU effort, one a repetition: the stock kernel's busy SM-time over the arm's."""
    return [s["stock"][r] / s["arm"][r] for r in s["arm"]]


def control(s: Mapping[str, Rep]) -> float:
    """The median of the control's twin over its original, repetition by repetition: one where the method resolves."""
    return statistics.median(s["twin"][r] / s["original"][r] for r in s["twin"])


def guard(result: Mapping[str, Any], aa: float, tolerance: float) -> Guard:
    """Held where the arm's verifier accepted every shape's transcript and the control is within ``tolerance`` of one."""
    v = result.get("verification") or {}
    rows = v.get("rows") or []
    if not v.get("ok") or not rows:
        why = next((f"{r['shape']}: {r.get('why')}" for r in rows if not r.get("accepted")), "no row verified")
        return Guard(False, f"the arm's verifier did not accept the transcript: {why}")
    if abs(aa - 1) > tolerance:
        return Guard(False, f"the stock-against-stock control is {aa:.4f}, beyond {tolerance:g} of one: the method does "
                            "not resolve the arm")
    return Guard(True, f"the arm's verifier accepted {len(rows)} transcripts ({rows[0].get('accept_line')}); the "
                       f"stock-against-stock control is {aa:.4f}")


PARAMETERS: dict[str, Parameter] = {
    "shapes": "m2048-n10240-k8192,m2048-n8192-k8192,m2048-n57344-k8192,m2048-n8192-k28672", "reps": 20, "gpu": "0",
    "cubin": "", "tolerance": 0.02}


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """The scheme ``configuration``'s arm against stock; the sides by repetition and the control in ``out``/parts.json."""
    if configuration not in SCHEMES:
        raise Refused(f"--configuration {configuration}: a scheme, one of {', '.join(SCHEMES)}")
    if int(p["reps"]) < 2:
        raise Refused("--reps: at least 2, for an interval")
    scheme, shapes = SCHEMES[configuration], str(p["shapes"]).split(",")
    t = traced(scheme, p, out)
    s = sides(t.result, t.busy, scheme.family, shapes)
    aa = control(s)
    (out / "parts.json").write_text(json.dumps({"sides": s, "control": aa}, indent=1, sort_keys=True) + "\n")
    return Measured({"useful_share": useful(s)}, guard(t.result, aa, float(p["tolerance"])), t.binaries)


BENCHMARK = Benchmark(
    question="What share of the honest developer's GPU effort stays useful work under PoUW?",
    numbers=(Number("useful_share", "busy SM-time, the fastest stock kernel's over the scheme's arm's (the design "
                    "rule's floor is 0.5)", "higher"),),
    baseline="the fastest stock kernel of the scheme's scaling on each of one model layer's linears, by wall time, "
             "paired repetition by repetition; the control is that kernel against its own twin",
    guard="the arm's verifier accepts every shape's transcript, and the stock-against-stock control is within the "
          "tolerance of one",
    parameters=PARAMETERS,
    measure=measure,
)
