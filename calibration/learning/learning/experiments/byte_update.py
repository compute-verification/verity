"""A single next-byte SGD update and a readout using its updated weights."""

import math

import torch
from torch.nn import functional as F

from .. import compiler, corpus, require


def features(x):
    return ((x.long()[:, None] >> torch.arange(8)) & 1).float()


def loss(w, x, y):
    return F.cross_entropy(x @ w, y)


def step(w, x, y):
    grad, before = torch.func.grad_and_value(loss)(w, x, y)
    updated = w - 0.25 * grad
    return updated, before, x @ updated


def size(p, costs):
    """Separate the final diagnostic batch from the training computation."""
    from verity.circuits import codec
    from verity.circuits.parts import n_members

    total = costs[codec.descriptor_id(p.root)]
    readout = p.root.body.nodes[-1]
    require(
        readout.fn.id.startswith("LinearRef_v1") and n_members(readout) == 4,
        "expected final linear readout",
    )
    extra = costs[codec.descriptor_id(readout.fn)] * n_members(readout)
    return dict(
        word_gates=p.circuit.size,
        boolean=total.gates,
        ands=total.ands,
        update_boolean=total.gates - extra.gates,
        readout_boolean=extra.gates,
    )


def inspect(raw, column):
    """Follow one readout dot, then the gradient dots producing its weights."""
    compiler.imports()
    from verity.circuits import codec, count
    from verity.circuits.boundary import gate_prim
    from verity.circuits.layout import resolve
    from verity.circuits.program import is_input
    from verity.circuits.restrict import program

    p = program(raw)
    circuit = p.circuit
    costs = count.count(p)
    summary = size(p, costs)
    require(type(column) is int and 0 <= column < 256, "invalid class")

    def output(i):
        return resolve(circuit.root_scope, p.root.body.ret[i])

    def operands(i, op):
        gate = circuit.gate(i)
        require(gate.prim.id == op, "unexpected update wiring")
        return gate.operands

    block = set()
    macs = []
    wires = []
    current = output(8 * 256 + 1 + column)
    for j in reversed(range(8)):
        macs.append(current)
        _, w, current = operands(current, "F32Fma_v1")
        require(w == output(j * 256 + column), "readout did not use updated weight")
        wires.append(w)
        _, scale = operands(w, "F32Sub_v1")
        dot, _ = operands(scale, "F32Mul_v1")
        block.update((w, scale))
        for _ in range(4):
            block.add(dot)
            _, _, dot = operands(dot, "F32Fma_v1")
    # Only inputs and zero-cost constants are free. Count every other boundary wire once.
    incoming = set()
    gates = 0
    for i in block:
        gate = circuit.gate(i)
        gates += costs[codec.descriptor_id(gate.prim)].gates
        incoming.update(gate.operands)
    boundary = []
    bits = 0
    for i in sorted(incoming - block):
        prim = gate_prim(p, i)
        if is_input(prim) or prim.id.startswith("Const32["):
            continue
        boundary.append(i)
        bits += prim.ret.w
    return dict(
        **summary,
        witness=dict(
            column=column,
            macs=macs,
            weights=wires,
            block=sorted(block),
            incoming=boundary,
            advice_bits=bits,
            boolean=gates,
        ),
    )


def run(train, valid, root):
    compiler.imports()
    from verity.circuits import codec, count

    args = (torch.zeros(8, 256), features(train[:4]), train[1:5].long())
    p = compiler.derive(step, args, theta=[0])
    outputs = step(*args)
    verified = compiler.check_words(p, args, outputs)
    raw = b"".join(codec.descriptor_chunks(p))
    key = corpus.store_bytes(root, "circuits", raw)
    result = size(p, count.count(p))
    updated, before, logits = outputs

    def bpb(t):
        return t.item() / math.log(2)

    x, y = features(valid[:4096]), valid[1:4097].long()
    result.update(
        experiment="byte-update",
        ok=True,
        torch=torch.__version__,
        circuit=key,
        verified_words=verified,
        changed=int((updated != args[0]).sum()),
        train_bpb=[bpb(before), bpb(F.cross_entropy(logits, args[2]))],
        validation_bpb=[bpb(loss(w, x, y)) for w in (args[0], updated)],
    )
    corpus.append(root, result)
    return result
