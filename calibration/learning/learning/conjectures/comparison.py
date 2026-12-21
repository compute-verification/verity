"""Compare plain LoRA with 16 full AdamW updates under additive reference costs."""

import argparse
import json
import operator
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import torch

from .. import compiler, corpus, require
from ..build import BATCH, CONTEXT, DEPTH, WIDTH, graph
from ..programs.transformer import Decoder
from ..programs.updates import PROGRAMS, Adapter, adapt

# Static rearrangements are wiring in a Boolean circuit.
WIRING = {
    "view",
    "transpose",
    "t",
    "expand",
    "_unsafe_view",
    "cat",
    "split",
    "alias",
    "clone",
    "slice",
    "detach",
    "permute",
}


def signature(x):
    """Identify a kernel by typed shapes and all constant arguments."""
    if isinstance(x, torch.fx.Node):
        return signature(x.meta["val"])
    if isinstance(x, torch.Tensor):
        return str(x.dtype), tuple(x.shape)
    if isinstance(x, (tuple, list)):
        return tuple(map(signature, x))
    if isinstance(x, dict):
        return signature(sorted(x.items()))
    return type(x).__name__, repr(x)


@lru_cache(None)
def scalar(op, dtype):
    """Use the same reference arithmetic as the dot compiler."""
    compiler.imports()
    from verity.circuits import codec, count

    dest = torch.bfloat16 if dtype == torch.float32 else torch.float32
    fn = torch.add if op == "add" else lambda x: x.to(dest)
    args = [torch.ones(1, dtype=dtype) for _ in range(2 if op == "add" else 1)]
    p = compiler.derive(fn, args, theta=[])
    return count.count(p)[codec.descriptor_id(p.root)].gates


def inventory(fx, model, *, full):
    """Price additions and casts. Retain multiplicities for every other kernel."""
    variables = [p for p in model.parameters() if p.requires_grad]
    shared = Counter(
        step=1, tensors=len(variables), scalars=sum(p.numel() for p in variables)
    )
    gates = 0
    floats = {torch.bfloat16, torch.float32}
    for node in fx.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        require(node.op == "call_function", "unexpected FX node")
        op = node.target
        if op in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            continue  # priced by build
        if op == operator.getitem or str(op).split(".")[1] in WIRING:
            continue
        if op == torch.ops.aten.add.Tensor and not node.kwargs:
            if all(isinstance(t, torch.fx.Node) for t in node.args):
                x, y = (t.meta["val"] for t in node.args)
                z = node.meta["val"]
                if (
                    x.shape == y.shape == z.shape
                    and x.dtype == y.dtype == z.dtype in floats
                ):
                    gates += z.numel() * scalar("add", z.dtype)
                    continue
        if op == torch.ops.aten._to_copy.default:
            x, y = node.args[0].meta["val"], node.meta["val"]
            if {x.dtype, y.dtype} == floats and x.shape == y.shape:
                gates += y.numel() * scalar("cast", x.dtype)
                continue
        if op == torch.ops.aten.native_layer_norm_backward.default:
            # The full kernel returns all gradients. We can discard unwanted outputs.
            mask = node.args[-1]
            require(
                len(node.args) == 8
                and len(mask) == 3
                and not node.kwargs
                and (not full or all(mask)),
                "unexpected LayerNorm gradients",
            )
            key = signature(node.args[:-1])
        else:
            key = signature((node.args, node.kwargs, node.meta["val"]))
        shared[str(op), key] += 1
    return gates, shared


def cost(root, row):
    arm, n = row["arm"], row["steps"]
    rule = PROGRAMS[arm]
    full = arm == "full"
    require(
        (full or rule.rank and not rule.mask)
        and not rule.terminal and not rule.bits
        and rule.optimizer == "adamw"
        and row.get("update_batch", BATCH) == BATCH,
        "expected full or plain LoRA at the reference batch",
    )
    model = adapt(Decoder(WIDTH, DEPTH, CONTEXT), arm)
    fx, info = graph(model, torch.zeros(BATCH, CONTEXT + 1, dtype=torch.long))
    (phase,) = row["phases"]
    saved = corpus.read(root, "graphs", phase["graph"])
    require(
        phase["batches"] == n and all(saved[k] == v for k, v in info.items()),
        "build graph changed",
    )
    each, counts = inventory(fx, model, full=full)
    # The final adapter product is already in reference_dot_gates.
    folded = sum(
        m.base.weight.numel() for m in model.modules() if isinstance(m, Adapter)
    )
    fixed = (
        row["reference_dot_gates"] + n * each + folded * scalar("add", torch.float32)
    )
    return fixed, {k: n * v for k, v in counts.items()}


def compare(candidate, reference):
    """A cost bound uniform over nonnegative, shared prices, or no bound."""
    a, uses = candidate
    r, baseline = reference
    require(r > 0, "empty reference")
    unmatched = sum(1 for k in uses if not baseline.get(k))
    ratio = None
    if not unmatched:
        ratio = max(
            [Fraction(a, r)] + [Fraction(v, baseline[k]) for k, v in uses.items()]
        )
    return dict(
        priced=a,
        reference_priced=r,
        unmatched=unmatched,
        ratio_upper=str(ratio) if ratio is not None else None,
        below_trial=ratio is not None and ratio <= Fraction(5, 4) and 4 * a < 5 * r,
    )


def main(argv):
    p = argparse.ArgumentParser(
        prog="verity calibrate learning compare-cost", description=__doc__
    )
    p.add_argument(
        "run",
        type=Path,
        help="build directory containing full,0.0003,16 and plain LoRA candidates",
    )
    root = p.parse_args(argv).run
    torch.set_num_threads(1)
    rows = [
        json.loads(s) for s in (root / "evaluations.jsonl").read_text().splitlines()
    ]
    references = [
        r for r in rows if (r["arm"], r["lr"], r["steps"]) == ("full", 0.0003, 16)
    ]
    if len(references) != 1 or len(rows) < 2:
        p.error("build a pair with --lock full,0.0003,16 --lock lora-6x8,0.003,17")
    ref = references[0]
    baseline = cost(root, ref)
    for row in rows:
        if row is not ref:
            print(
                json.dumps(
                    dict(
                        arm=row["arm"],
                        steps=row["steps"],
                        lr=row["lr"],
                        **compare(cost(root, row), baseline),
                    )
                )
            )
