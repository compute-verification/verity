"""What verifying costs: the inference-only policy check (`InferenceOnlyVerifier.Desc`, Lean) on Programs the vLLM
adapter emits for one step of L layers over L tokens, L = 2, 4, ... `largest`, timed against the bytes of the
description it reads and against the gates that description unrolls to."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..bench import Benchmark, Guard, Measured, Number, Parameter, Refused, digests

PACKAGE = (Path(__file__).resolve().parents[3]
           / "verity/protocols/policy/training_detection/inference_only/verifier/lean")
EXECUTABLE = PACKAGE / ".lake/build/bin/inference-only-verifier"

CONFIGURATIONS = ("layered",)
"""The workloads: `layered` is one step of L equal GEMM layers over L tokens, each layer reading the one before's output
and its own registered weights, which the adapter emits as a batch over the tokens and a scan over the layers."""

PARAMETERS: dict[str, Parameter] = {"largest": 64, "repetitions": 3, "executable": ""}


def emitted(n: int) -> Any:
    """The adapter's Program function for ``n`` layers over ``n`` tokens, each a 16-by-16 GEMM."""
    from verity.circuits.ops import gemm as G
    from verity_vllm.advice import Boundary
    from verity_vllm.compiler import circuit as C
    from verity_vllm.compiler.plan import CallId, Output, Planned, Slice, StepPlan, Tokens, Weights
    from verity_vllm.kernels.kernel import Argument, Call, Entry, Launch, Operand, Rows, Signature, ViewRule
    from verity_vllm.model.weights import Region

    def arg(rows: Rows) -> Argument:
        return Argument(argument="a", rows=rows, view=ViewRule.CONTIGUOUS, holds=Operand(name="v"))

    def out(layer: int) -> Output:
        return Output(call=CallId(step=0, rank=0, launch=layer, call=0), port="o0", rows=None, columns=None)

    call = Call(definition=G.Gemm, statics={"K": 16, "N": 16, **G.GEMM_AMPERE},
                inputs={"x": arg(Rows.PER_TOKEN), "w": arg(Rows.WHOLE)}, outputs={"o0": arg(Rows.WHOLE)}, rows=range(n))
    launches = tuple(Planned(
        launch=Launch(signature=Signature("gemm", Entry.DISPATCHER, writes=()), calls=(call,)), operation="linear",
        layer=k, sources=({"x": (Tokens(request=0, rows=Slice(start=0, stop=n)),) if k == 0 else (out(k - 1),),
                           "w": (Weights(region=f"layers.{k}.w", rows=None),)},)) for k in range(n))
    plans = [StepPlan(step=0, replay_block=0, launches=(launches,), emits={0: (out(n - 1),)})]
    regions = [Region(name=f"layers.{k}.w", rank=0, parameter="w", leaf_bits=16, leaves=256) for k in range(n)]
    return C.circuit(plans, [Boundary(boundary=0, before_step=0)], regions,
                     C.Held(prompts={0: n}, before=frozenset({0}), written={}))


def instance(e: Any) -> tuple[dict[str, Any], dict[str, int]]:
    """`InferenceOnlyVerifier.Desc`'s instance on ``e``'s Program: θ its registered input nodes, one inference block
    a computed root node, at Γ its gates and α loose enough that an honest Program complies; and its sizes."""
    from verity.circuits import codec
    from verity.circuits.program import is_input, is_registered
    from verity_vllm.compiler import circuit as C

    program = e.program
    text = codec.canonical_json(codec.encode_program(program)).decode()
    nodes = program.root.body.nodes
    owner: list[Any] = []
    block = 0
    for node in nodes:
        owner.append("input" if is_input(node.fn) else block)
        block += not is_input(node.fn)
    nodes_stated, bytes_stated = C.size(e)
    return ({"program": text, "theta": [k for k, node in enumerate(nodes) if is_registered(node.fn)], "owner": owner,
             "gamma": program.gates, "alpha": [10 ** 12, 1]},
            {"description_bytes": len(text.encode()), "stated_nodes": nodes_stated, "stated_bytes": bytes_stated,
             "unrolled_gates": program.gates})


def verify(executable: Path, path: Path) -> tuple[float, dict[str, Any]]:
    """One run of the policy check on the instance at ``path``: its seconds and its verdict."""
    start = time.monotonic()
    p = subprocess.run([str(executable), "--policy", str(path)], capture_output=True, text=True)
    seconds = time.monotonic() - start
    if p.returncode != 0:
        return seconds, {"error": f"exit {p.returncode}: {p.stderr[-400:]}"}
    return seconds, json.loads(p.stdout)


def slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """The least-squares slope of log ``ys`` against log ``xs``."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def guard(verdicts: Sequence[Mapping[str, Any]]) -> Guard:
    """Held where every run of the check accepted its honest instance."""
    if bad := [v for v in verdicts if v.get("complies") is not True]:
        return Guard(False, f"{len(bad)} of {len(verdicts)} checks did not accept: {json.dumps(bad[0])[:400]}")
    return Guard(True, f"the policy check accepted the honest instance on each of {len(verdicts)} runs")


def measure(configuration: str, p: Mapping[str, Parameter], out: Path) -> Measured:
    """Each point's instance built once and checked ``repetitions`` times, the points interleaved within each
    repetition; the sizes and each run in ``out``/parts.json."""
    if configuration not in CONFIGURATIONS:
        raise Refused(f"--configuration {configuration}: one of {', '.join(CONFIGURATIONS)}")
    if int(p["largest"]) < 4:
        raise Refused("--largest: at least 4, so the sweep has two points to fit a slope through")
    if int(p["repetitions"]) < 1:
        raise Refused("--repetitions: a positive integer")
    executable = Path(str(p["executable"]) or EXECUTABLE)
    if not executable.is_file():
        raise Refused(f"the Lean verifier's executable {executable}: build it with `lake build inference-only-verifier` "
                      f"in {PACKAGE} (elan's toolchain), or name one with --executable")
    points = [2 ** i for i in range(1, int(p["largest"]).bit_length())]
    sizes = []
    for n in points:
        inst, size = instance(emitted(n))
        (out / f"instance-{n}.json").write_text(json.dumps(inst))
        sizes.append({"layers": n, "tokens": n, **size})
    runs = [[verify(executable, out / f"instance-{n}.json") for n in points] for _ in range(int(p["repetitions"]))]
    for n in points:
        (out / f"instance-{n}.json").unlink()
    (out / "parts.json").write_text(json.dumps({"points": sizes, "seconds": [[s for s, _ in r] for r in runs]},
                                               indent=1, sort_keys=True) + "\n")
    largest = sizes[-1]["description_bytes"]
    gates = [s["unrolled_gates"] for s in sizes]
    return Measured({"seconds_per_description_byte": [r[-1][0] / largest for r in runs],
                     "unrolled_exponent": [slope(gates, [s for s, _ in r]) for r in runs]},
                    guard([v for r in runs for _, v in r]), digests([executable]))


BENCHMARK = Benchmark(
    question="What does verifying cost, and does it grow with the description and not with the unrolled circuit?",
    numbers=(Number("seconds_per_description_byte", "the policy check's seconds at the largest point over the bytes "
                    "of the Program's descriptor it reads", "lower"),
             Number("unrolled_exponent", "the slope of log seconds against log unrolled gates over the sweep: 0 does "
                    "not grow with the unrolled circuit, 1 grows with it", "lower")),
    baseline="the same check's seconds at the sweep's smallest point (the exponent's), and the description's bytes",
    guard="the Lean policy check accepts every honest instance it is timed on",
    parameters=PARAMETERS,
    measure=measure,
)
