"""Prepare continuation programs offline. Compile reference dots once per precision and length."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from math import prod
from pathlib import Path

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import compiler, corpus, require
from .conjectures.coverage import ADVICE, BATCH, CONTEXT, DEPTH, WIDTH, witness
from .matrices import products
from .programs.transformer import Decoder
from .programs.updates import (
    PROGRAMS,
    Adapter,
    adapt,
    parse_lock,
    phases,
    validate_trial,
)
from .witnesses.projections import locate, schedule, sources


@lru_cache(None)
def dot(root, dtype, k):
    compiler.imports()
    from verity.circuits import codec, count
    from verity.circuits.layout import resolve

    x = torch.zeros(1, k, dtype=dtype)
    program = compiler.derive(lambda a, b: a @ b.T, (x, x.clone()), theta=[1])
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


def graph(model, batch):
    """Explicit parameter inputs, one scalar loss and the gradients for this phase."""
    params = dict(model.named_parameters())
    trained = [k for k, v in params.items() if v.requires_grad]

    def gradients(x, *args):
        named = dict(zip(params, args, strict=True))
        loss = torch.func.functional_call(model, named, (x,))
        return loss, *torch.autograd.grad(loss, [named[k] for k in trained])

    with sdpa_kernel(SDPBackend.MATH), torch.autocast("cpu", dtype=torch.bfloat16):
        fx = make_fx(gradients, tracing_mode="fake")(batch, *params.values())
    require(
        not any(n.op == "get_attr" for n in fx.graph.nodes), "implicit graph inputs"
    )
    return fx, dict(inputs=["tokens", *params], gradients=trained, code=fx.code)


def lower(root, model, batch):
    fx, info = graph(model, batch)
    parameters = dict(
        zip(
            (n for n in fx.graph.nodes if n.op == "placeholder"),
            info["inputs"],
            strict=True,
        )
    )

    def inputs(node):
        if node in parameters:
            return {parameters[node]}
        return set().union(*(inputs(x) for x in node.all_input_nodes))

    projections = list(sources(model))
    ops = []
    shapes = Counter()
    for node in fx.graph.nodes:
        if node.target not in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            continue
        a, b = [p.meta["val"] for p in node.args[:2]]
        copies = prod(a.shape[:-2])
        m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
        require(
            a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float32),
            "unsupported product",
        )
        op = dict(
            node=node.name,
            shape=(m, k, n),
            copies=copies,
            dtype=str(a.dtype),
            **dot(root, a.dtype, k),
        )
        if node.target == torch.ops.aten.mm.default and projections:
            name, shape, _, _ = projections.pop(0)
            require(
                shape == (n, k)
                and m == batch.shape[0] * (batch.shape[1] - 1)
                and a.dtype == torch.bfloat16,
                "unexpected forward projection",
            )
            require(
                name + ".weight" in inputs(node.args[1]), "projection input mismatch"
            )
            op["projection"] = name
        ops.append(op)
        shapes[m, k, n] += copies
    require(not projections, "missing forward projections")
    return corpus.store(root, "graphs", dict(info, products=ops)), ops, shapes


def prepare(root, arm, steps, rate, advice, *, update_batch=BATCH):
    """Repeat one description per phase. Include adapter readout exactly once."""
    model = adapt(Decoder(WIDTH, DEPTH, CONTEXT), arm)
    require(1 <= update_batch <= BATCH, "invalid continuation batch")
    batch = torch.zeros(update_batch, CONTEXT + 1, dtype=torch.long)
    plan = schedule(arm, steps)
    seq = []
    counts = Counter()
    gates = 0
    for n, lr, opt, acc in phases(model, arm, steps, rate):
        key, ops, shapes = lower(root, model, batch)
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
    for name, layer in model.named_modules():
        if isinstance(layer, Adapter):
            m, k = layer.b.weight.shape
            n = layer.a.weight.shape[1]
            kernel = dot(root, torch.float32, k)
            merge.append(dict(name=name, shape=(m, k, n), **kernel))
            counts[m, k, n] += 1
            gates += m * n * kernel["gates"]
    step, once, offset = products(arm, batch=update_batch)
    expected = (
        Counter({shape: (steps - offset) * v for shape, v in step.items()}) + once
    )
    require(counts == expected, "FX and eager matrix shapes disagree")
    return dict(
        arm=arm,
        steps=steps,
        update_batch=update_batch,
        lr=rate,
        torch=torch.__version__,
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
    torch.set_num_threads(1)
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
                        "advice_bits",
                        "uncovered_macs",
                        "uncovered_over_allowance",
                        "reference_dot_gates",
                    )
                }
            ),
            flush=True,
        )
