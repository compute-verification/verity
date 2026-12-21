"""Prepare continuation programs offline. Compile reference dots once per precision and length."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import jax

from . import compiler, corpus, require
from .matrices import operations, products
from .programs.updates import PROGRAMS, parse_lock, phases, validate_trial
from .witnesses.projections import (
    ADVICE,
    BATCH,
    CONTEXT,
    DEPTH,
    WIDTH,
    locate,
    schedule,
    witness,
)


@lru_cache(None)
def dot(root, dtype, k):
    compiler.imports()
    from op_circuits.registry.ref_prims import LinearRef

    from verity.circuits import Program, bind, codec, count
    from verity.circuits.layout import resolve

    program = Program(bind(LinearRef, K=k, N=1, DT=dtype, BIAS=False), theta=["w"])
    weights = program.input_coll(1).refs
    require(
        all(
            resolve(program.circuit.root_scope, r) == k + i
            for i, r in enumerate(weights)
        ),
        "unexpected weight port",
    )
    cost = count.count(program)[codec.descriptor_id(program.root)]
    key = corpus.store_bytes(
        root, "circuits", b"".join(codec.descriptor_chunks(program))
    )
    return dict(circuit=key, gates=cost.gates, ands=cost.ands)


def lower(root, arm, batch, plan, dense):
    """Price JAX product geometry under hypothetical BF16 projection arithmetic."""
    forward, backward, readout = operations(arm, WIDTH, DEPTH, batch, CONTEXT, dense)
    projections = list(plan["matrices"].items())
    ops = []
    shapes = Counter()
    for i, (shape, copies) in enumerate(forward + backward):
        m, k, n = shape
        op = dict(
            node=f"dot{i}",
            shape=shape,
            copies=copies,
            dtype="bf16",
            **dot(root, "bf16", k),
        )
        if i < len(forward) and copies == 1 and m == batch * CONTEXT:
            name, entry = projections.pop(0)
            require(entry["shape"] == (n, k), "unexpected forward projection")
            op["projection"] = name
        ops.append(op)
        shapes[shape] += copies
    require(not projections, "missing forward projections")
    return corpus.store(root, "graphs", dict(products=ops)), ops, shapes, readout


def prepare(root, arm, steps, rate, advice, *, update_batch=BATCH):
    """Repeat one description per phase. Include adapter readout exactly once."""
    require(1 <= update_batch <= BATCH, "invalid continuation batch")
    plan = schedule(arm, steps)
    seq = []
    counts = Counter()
    gates = 0
    for n, lr, opt, acc in phases(arm, steps, rate):
        when = PROGRAMS[arm].dense
        dense = bool(when) and ((when == "first") == (not seq))
        key, ops, shapes, readout = lower(root, arm, update_batch, plan, dense)
        seq.append(
            dict(
                graph=key, batches=n, optimizer=opt, lr=lr, accumulation=n if acc else 1
            )
        )
        for shape, copies in shapes.items():
            counts[shape] += copies * n
        gates += n * sum(
            op["gates"] * op["copies"] * op["shape"][0] * op["shape"][2] for op in ops
        )

    merge = []
    for (shape, copies), name in zip(
        readout,
        (k[:-2] for k in sorted(plan["matrices"]) if k.endswith(".a")),
        strict=True,
    ):
        m, k, n = shape
        kernel = dot(root, "f32", k)
        merge.append(dict(name=name, shape=shape, **kernel))
        counts[shape] += copies
        gates += m * n * kernel["gates"] * copies
    step, once, offset = products(arm, batch=update_batch)
    expected = (
        Counter({shape: (steps - offset) * v for shape, v in step.items()}) + once
    )
    require(counts == expected, "phase and aggregate matrix shapes disagree")
    return dict(
        arm=arm,
        steps=steps,
        update_batch=update_batch,
        lr=rate,
        jax=jax.__version__,
        precision="hypothetical BF16 products, FP32 merge",
        phases=seq,
        merge=merge,
        witness=corpus.store(root, "witnesses", plan),
        budget_bits=advice,
        reference_dot_gates=gates,
        **witness(arm, steps, advice, batch=update_batch),
    )


def inspect(root, row, name, batch, token, out, inner):
    """Resolve one projection weight to a source and the corresponding dot input."""
    compiler.imports()
    from verity.circuits.program import is_input
    from verity.circuits.restrict import program

    plan = corpus.read(root, "witnesses", row["witness"])
    source = locate(plan, row["budget_bits"], name, batch, out, inner)
    for phase in row["phases"]:
        if batch < phase["batches"]:
            graph = corpus.read(root, "graphs", phase["graph"])
            op = next(p for p in graph["products"] if p.get("projection") == name)
            require(0 <= token < op["shape"][0], "invalid token")
            p = program(corpus.read_bytes(root, "circuits", op["circuit"]))
            index = op["shape"][1] + inner
            require(is_input(p.circuit.gate(index).prim), "expected input")
            # BF16 reference dots finish with one cast after the chain of FP32 FMAs.
            mac = p.circuit.size - 1 - op["shape"][1] + inner
            gate = p.circuit.gate(mac)
            require(gate.prim.id == "F32Fma_v1", "expected reference FMA")
            cast = p.circuit.gate(gate.operands[1])
            require(
                cast.prim.id == "Bf16ToF32_v1" and tuple(cast.operands) == (index,),
                "weight port mismatch",
            )
            return dict(
                mac=mac,
                node=op["node"],
                dot=(token, out),
                circuit=op["circuit"],
                weight_ref=index,
                source=source,
            )
        batch -= phase["batches"]
    raise ValueError("batch outside schedule")


def main(argv):
    p = argparse.ArgumentParser(
        prog="verity calibrate learning build", description=__doc__
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new directory for circuits, witnesses and evaluations",
    )
    p.add_argument(
        "--arm",
        choices=PROGRAMS,
        action="append",
        metavar="PROGRAM",
        help="repeat to build a subset (default all programs)",
    )
    p.add_argument(
        "--lock",
        action="append",
        type=parse_lock,
        metavar="PROGRAM,LR,STEPS",
        help="repeat for paired programs, e.g. full,0.0003,16",
    )
    p.add_argument("--steps", type=int, help="total batches including any dense step")
    p.add_argument("--lr", type=float)
    p.add_argument("--update-batch", type=int, default=BATCH)
    p.add_argument(
        "--advice",
        type=int,
        default=ADVICE,
        help="bits for the weight decoder (default 1048576, use 0 for wiring alone)",
    )
    a = p.parse_args(argv)
    arms = a.arm or list(PROGRAMS)
    if a.lock:
        require(
            a.arm is None and a.steps is None and a.lr is None,
            "use either locks or common settings",
        )
        trials = a.lock
    else:
        trials = [
            (
                arm,
                a.lr if a.lr is not None else 0.003,
                a.steps if a.steps is not None else 17,
            )
            for arm in arms
        ]
    require(len(set(trials)) == len(trials) and a.advice >= 0, "invalid build settings")
    for trial in trials:
        validate_trial(*trial)
    a.output.mkdir(parents=True, exist_ok=False)
    for arm, rate, n in trials:
        row = prepare(a.output, arm, n, rate, a.advice, update_batch=a.update_batch)
        corpus.append(a.output, row)
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "arm",
                        "steps",
                        "lr",
                        "macs",
                        "projection_macs",
                        "reference_dot_gates",
                    )
                }
            ),
            flush=True,
        )
