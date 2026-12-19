"""What share of the honest developer's GPU effort stays useful work under PoUW: one linear served by the PoUW kernel
(`PearlCDeviceRun.gemm`, a pass of calls with its commitment) timed against the stock FP8 GEMM vLLM serves it with, each
to completion on an otherwise idle card, so a side's GPU effort is its time."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, commit, digests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
PROVER = ROOT / "verity/protocols/accounting/compute/pouw/prover"
CONFIGURATIONS = ("pearl-plus",)
NEEDS = ("pouw needs a card a kernel build runs on, visible to nvidia-smi, and that build's cubin (--cubin, made by its "
         f"build.sh under {PROVER.relative_to(ROOT)}/kernels)")
E4M3_MAX = 448


def build(arch: str) -> Path:
    """An architecture's build of the kernels (`sm_90a`: pearl_c_sm90), whose build.sh makes the cubin."""
    return PROVER / "kernels" / f"pearl_c_{arch.replace('_', '').removesuffix('a')}"


@dataclass(frozen=True)
class Card:
    """The one seam that needs the GPU: the kernel loaded from its cubin, the kernel scheme the configuration runs on this
    card, the device the operands live on, the stock GEMM prepared on two operands, and the seconds a call takes to
    complete on the device."""

    kernel: Any
    scheme: str
    device: Any
    stock: Callable[[Any, Any], Callable[[], Any]]
    seconds: Callable[[Callable[[], Any]], float]
    binaries: Mapping[str, str]


def card(configuration: str, p: Mapping[str, Parameter]) -> Card:
    if not shutil.which("nvidia-smi") or not p["cubin"]:
        raise Refused(NEEDS)
    import torch
    from verity.protocols.accounting.compute.pouw.prover import schemes
    from verity.protocols.accounting.compute.pouw.prover.serving.pearl_c import Kernel
    from verity.protocols.run import schemes as declared
    from verity.site.device import gpu_card_reporting

    sheet = gpu_card_reporting(torch.cuda.get_device_name(0), directory=ROOT / "calibration/hardware/cards")
    try:
        runs = schemes.of(declared.get(configuration), sheet["short"], pinned=True, arch=sheet["arch"])
    except LookupError as e:
        raise Refused(str(e)) from e
    cubin = Path(str(p["cubin"]))

    def seconds(call: Callable[[], Any]) -> float:
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        return time.perf_counter() - start

    return Card(Kernel.load(str(build(sheet["arch"])), str(cubin)), runs.name,
                torch.device("cuda"), stock, seconds, digests([cubin]))


def stock(x: Any, weight: Any) -> Callable[[], Any]:
    """vLLM's FP8 GEMM (`cutlass_scaled_mm`) of x by weight's transpose, each as E4M3 codes under a scale a row, the
    scaling of the kernel's useful product. The codes are made here, once, so the call is the GEMM alone."""
    import torch
    from vllm import _custom_ops  # noqa: F401 - registers torch.ops._C

    def codes(t: Any) -> tuple[Any, Any]:
        scale = t.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / E4M3_MAX
        return (t.float() / scale).to(torch.float8_e4m3fn), scale

    (a, scale_a), (b, scale_b) = codes(x), codes(weight)
    y = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    b, scale_b = b.t(), scale_b.t().contiguous()
    return lambda: torch.ops._C.cutlass_scaled_mm(y, a, b, scale_a, scale_b, None)


def served(c: Card, weight: Any, tiles: int, rows: int) -> Any:
    """The served run of one linear whose weight is ``weight``, on an epoch of its own: a pass holds ``tiles`` tiles
    and ``rows`` rows."""
    from verity.protocols.accounting.compute.pouw.prover import schemes
    from verity.protocols.accounting.compute.pouw.verifier.audit import weights_root
    from verity.protocols.accounting.compute.pouw.verifier.coins import Challenger
    from verity_torch.pouw.pearl_c import run_device

    weights = {0: weight}
    salts = run_device.fresh_weight_salts(weights)
    roots = run_device.weight_roots(c.kernel, weights, c.scheme, weight_salts=salts)
    challenger = Challenger(0, os.urandom)
    return run_device.PearlCDeviceRun(
        schemes.get(c.scheme), f"pouw:{c.scheme}", c.kernel, weights, roots, challenger.commitment,
        challenger.open("salt", weights_root(roots)), capacity=tiles, flag_rows=rows, weight_salts=salts)


def reference() -> Any:
    """Pearl+'s reference replay, a script loaded from its path."""
    name = "pouw_reference_replay"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, PROVER / "clear/verify_run.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def replayed(run: Any, x: Any, weight: Any, out: Path, samples: int) -> Guard:
    """Whether the reference replay accepts a pass of one call that ``run`` retains under ``out``, at ``samples`` tiles
    sampled on this process's coins."""
    kept = out / "pass"
    run.begin(retain=str(kept))
    run.gemm(0, x, weight, None)
    run.end()
    (kept / "coins.json").write_text(json.dumps(run.coins.to_json()) + "\n")
    replay = reference()
    verdict = replay.verify(kept / "manifest.json", samples, os.cpu_count() or 1, commit()[0], source=os.urandom(32),
                            fast=True, coins=replay.epoch_coins(kept / "coins.json"))
    return Guard(bool(verdict["accepted"]), f"Pearl+'s reference replay of a retained pass of the timed call: "
                                            f"{verdict['line']}")


PARAMETERS: dict[str, Parameter] = {"m": 2048, "n": 8192, "k": 8192, "calls": 8, "reps": 20, "samples": 3, "cubin": ""}


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """An m x k activation through one n x k linear: each repetition a pass of ``calls`` calls on each side in turn."""
    if configuration not in CONFIGURATIONS:
        raise Refused(f"--configuration {configuration}: a PoUW scheme, one of {', '.join(CONFIGURATIONS)}")
    m, n, k, calls, reps, samples = (int(p[name]) for name in ("m", "n", "k", "calls", "reps", "samples"))
    if reps < 2:
        raise Refused("--reps: at least 2, for an interval")
    c = card(configuration, p)
    import torch
    from verity.protocols.accounting.compute.pouw.prover.serving import pearl_c

    if calls not in range(1, pearl_c.CALL_CAPACITY + 1):
        raise Refused(f"--calls: 1 to {pearl_c.CALL_CAPACITY}, the calls one pass holds")
    if bad := pearl_c.refusals(c.scheme, {0: (n, k)}):
        raise Refused(f"{c.scheme} takes no {n} x {k} linear: {'; '.join(bad)}")
    seeded = torch.Generator().manual_seed(0)
    weight = (torch.randn(n, k, generator=seeded) / k ** 0.5).to(torch.bfloat16).to(c.device)
    x = torch.randn(m, k, generator=seeded).to(torch.bfloat16).to(c.device)
    kernel = c.kernel.run
    run = served(c, weight, calls * kernel.cdiv(-(-m // pearl_c.ROW_ALIGN) * pearl_c.ROW_ALIGN, kernel.TILE)
                 * (n // kernel.TILE), calls * m)
    gemm = c.stock(x, weight)

    def stock_pass() -> None:
        for _ in range(calls):
            gemm()

    def pouw_pass() -> None:
        for _ in range(calls):
            run.gemm(0, x, weight, None)
        run.end()

    stock_pass()
    pouw_pass()
    took: list[tuple[float, float]] = []
    for _ in range(reps):
        run.begin()
        took.append((c.seconds(stock_pass), c.seconds(pouw_pass)))
    guard = replayed(run, x, weight, out, samples)
    run.finish()
    return Measured({"useful_share": [s / q for s, q in took], "slowdown": [q / s for s, q in took]}, guard, c.binaries)


BENCHMARK = Benchmark(
    question="What share of the honest developer's GPU effort stays useful work under PoUW, and how much slower is a "
             "served linear?",
    numbers=(Number("useful_share", "the stock GEMM's time over the PoUW kernel's, its commitments included (the design "
                    "rule's floor is 0.5)", "higher"),
             Number("slowdown", "the PoUW kernel's time over the stock GEMM's", "lower")),
    baseline="vLLM's FP8 GEMM (cutlass_scaled_mm) on the same operands as E4M3 codes under a scale a row, on the same "
             "card, pass by pass in turn",
    guard="Pearl+'s reference replay (verify_run.py) accepts a retained pass of the timed call: each sampled tile's "
          "product recomputed exactly, every opening held to the committed roots",
    parameters=PARAMETERS,
    measure=measure,
)
