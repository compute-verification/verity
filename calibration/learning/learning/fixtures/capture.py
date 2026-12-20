"""Derive the whole learner with Verity, or evaluate a saved descriptor."""

import hashlib
from itertools import chain

from verity_torch.frontend.train_step import steps_program
from verity_vllm.definitions.numerics.serve3_reference import materialize

from verity.circuits import codec, count
from verity.circuits.boundary import gate_width
from verity.circuits.restrict import program

from . import regression as task
from . import require


def compile_program(live):
    require(
        hasattr(live, "circuit"),
        f"Verity refused trace: {getattr(live, 'reason', 'unknown')}",
    )
    raw = b"".join(codec.descriptor_chunks(live))
    key = hashlib.sha256(raw).hexdigest()
    counts = count.count(live)
    return key, raw, counts


def experiment(n, d, lr, train, designs, saved=None):
    def run(model, batches, _optimizers):
        train(model, batches, lr)

    batch = next(task.inputs(d, designs[0]))
    live = steps_program([run], task.start(d), [batch] * n, measured=None)
    key, raw, counts = compile_program(live)
    if saved is not None:
        require(saved == raw, "saved circuit differs from freshly derived program")
    p = live if saved is None else program(saved)
    circuit = p.circuit
    total = counts[codec.descriptor_id(circuit.root)]
    gates = [circuit.gate(i) for i in range(circuit.size)]
    require(
        sum(counts[codec.descriptor_id(g.prim)].gates for g in gates) == total.gates,
        "gate count mismatch",
    )
    macs = [[g.index, *map(int, g.operands)] for g in gates if g.prim.id == "F32Fma_v1"]
    require(macs, "no FP32 FMA gates for the weights-only measures")
    weights = sorted({m[2] for m in macs})
    free = [g.index for g in gates if g.prim.id == "Input32_v1"]
    require(
        all(gate_width(live, i) == 32 for i in weights + free), "expected FP32 operands"
    )

    def evaluate(data):
        if saved is None:
            return materialize(live, data)
        # The standalone descriptor has structure only. Use registered primitive
        # semantics from the same trace and operand indices from disk.
        tab = dict(zip(free, list(chain.from_iterable(data)), strict=True))
        for g in gates:
            if g.index not in tab:
                fn = live.circuit.gate(g.index).prim
                require(fn.id == g.prim.id, "primitive mismatch")
                tab[g.index] = fn.evaluate(*(tab[i] for i in g.operands))
        return tab

    trials = {}
    for design in designs:
        cases = []
        for batch in task.inputs(d, design):
            data, want = task.example(train, d, lr, n, batch)
            tab = evaluate(data)
            actual = [int(tab[i]) for i in circuit.root_outputs()]
            require(actual == want, "reference circuit disagrees with eager PyTorch")
            require(
                [int(tab[i]) for i in free] == list(chain.from_iterable(data)),
                "input order mismatch",
            )
            cases.append(
                {
                    "words": [int(tab[i]) for i in free + weights],
                    "output": actual,
                    "ratio": task.ratio(batch, actual),
                }
            )
        trials[design] = cases
    return {
        "id": key,
        "n": n,
        "lr": lr,
        "d": d,
        "boolean": total.gates,
        "ands": total.ands,
        "fma_gates": counts["F32Fma_v1"].gates,
        "macs": macs,
        "free": free,
        "weights": weights,
        "trials": trials,
    }, raw
