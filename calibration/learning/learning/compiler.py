"""Strict FX derivation and small-instance reference checks."""

import sys
from pathlib import Path

from . import require


def imports():
    root = Path(__file__).resolve().parents[3]
    paths = [
        str(root / p)
        for p in (".", "adapters/torch", "adapters/vllm", "library/circuits")
    ]
    sys.path[:0] = [p for p in paths if p not in sys.path]


def derive(step, args, *, theta):
    """Flatten once, preserving exactly the supplied weight tensor positions."""
    imports()
    from torch.utils._pytree import tree_flatten, tree_leaves, tree_unflatten
    from verity_torch.frontend.derive_graph import derive_graph
    from verity_torch.frontend.rules.training import training_rules

    from .trace import live_graph

    flat, spec = tree_flatten(args)

    def update(*xs):
        return tuple(tree_leaves(step(*tree_unflatten(xs, spec))))

    graph = live_graph(update, *flat)
    names = [n.name for n in graph.graph.nodes if n.op == "placeholder"]
    require(len(names) == len(flat), "FX input count changed")
    report = derive_graph(
        graph,
        [t.to("meta") for t in flat],
        mode="reference",
        rules=training_rules(),
        theta=[names[i] for i in theta],
    )
    require(report.program is not None, str(report.unsupported))
    return report.program


def words(t):
    import torch

    require(t.dtype in (torch.float32, torch.int64), "unsupported reference dtype")
    width = t.element_size() * 8
    flat = t.contiguous().reshape(-1).view(torch.int32 if width == 32 else torch.int64)
    return [v % (1 << width) for v in flat.tolist()]


def output_words(program, args):
    """Small-instance CPU oracle. Keep the transient word values out of the corpus."""
    from torch.utils._pytree import tree_leaves

    from verity.circuits.layout import resolve

    circuit = program.circuit
    values = reference_values(program, map(words, tree_leaves(args)))
    return (values[resolve(circuit.root_scope, r)] for r in circuit.root.body.ret)


def check_words(program, args, outputs):
    from torch.utils._pytree import tree_leaves

    actual = output_words(program, args)
    expected = (v for t in tree_leaves(outputs) for v in words(t))
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        require(a == b, f"reference disagrees with eager at output word {i}")
    return len(program.circuit.root.body.ret)


def reference_values(program, inputs):
    """Small-instance oracle shared with finite adapter fixtures."""
    from verity.circuits.evaluation.reference import evaluate_region
    from verity.circuits.layout import resolve

    circuit = program.circuit
    values = {}
    for i, words in enumerate(inputs):
        refs = program.input_coll(i).refs
        for ref, v in zip(refs, words, strict=True):
            values[resolve(circuit.root_scope, ref)] = v
    return evaluate_region(circuit, circuit[:], values)


def survey(graph, inputs):
    """Count only registered arithmetic. Never persist a program containing holes."""
    imports()
    from torch.utils._pytree import tree_leaves
    from verity.circuits import Program, codec, count
    from verity_torch.frontend.derive_graph import derive_graph
    from verity_torch.frontend.rules.training import training_rules
    from verity_torch.frontend.rules.training_survey import survey as inspect

    examples = [x.to("meta") for x in tree_leaves(inputs)]
    options = dict(mode="reference", rules=training_rules())
    output = next(n for n in graph.graph.nodes if n.op == "output")
    original = output.args
    try:
        output.args = (tuple(tree_leaves(original[0])),)
        holes, result = inspect(graph, examples, **options)
        missing = [{k: h[k] for k in ("node", "op", "reason")} for h in holes]
        if (
            not holes
            and not isinstance(result, Program)
            and result.reason == "side_input"
        ):
            strict = derive_graph(graph, examples, **options)
            result = strict.program or strict.unsupported
        if not isinstance(result, Program):
            return dict(holes=missing, refusal=result.reason, surveyed_gates=None)
        gates = count.count(result)[codec.descriptor_id(result.root)].gates
        return dict(holes=missing, refusal=None, surveyed_gates=gates)
    finally:
        output.args = original
