"""Expand small FP32 descriptors to ordered binary gates and explicit operand wires."""

import gzip
import json
from itertools import chain

from verity.circuits.defs import CompositeDefinition
from verity.circuits.program import Program
from verity.circuits.restrict import program

from . import require


def body(fn):
    """Bind one decoded word body to input bits, retaining its local wire order."""
    circuit = Program(
        CompositeDefinition(
            "LearningBits",
            1,
            (),
            lambda _: fn.signature(),
            lambda builder, _, *args: builder.call(fn, *args),
            register=False,
        )
    ).circuit
    return [
        (g.prim.id, tuple(g.operands)) for g in circuit.gates(0, circuit.size)
    ], circuit.root_outputs()


def export(root, r, raw):
    """Evaluate all instances in parallel, with one truth column per bit."""
    p = program(raw)
    bodies = {name: body(fn) for name, fn in p.boolean.items()}
    cases = list(chain.from_iterable(r["trials"].values()))

    def columns(field, i):
        return [
            sum(((case[field][i] >> bit) & 1) << j for j, case in enumerate(cases))
            for bit in range(32)
        ]

    # Input wires 0 and 1 have fixed values. NOT x is XOR x 1 at the same cost.
    values = [0, (1 << len(cases)) - 1]
    words = {}
    for i, wire in enumerate(r["free"]):
        words[wire] = list(range(len(values), len(values) + 32))
        values.extend(columns("words", i))
    first = len(values)
    macs = []
    ands = 0
    path = root / (r["id"] + ".bits.json.gz")
    with gzip.open(path, "wt", compresslevel=1) as out:
        out.write('{"fixed":{"0":0,"1":1},"inputs":' + json.dumps(words) + ',"gates":[')
        out.write(",".join(['{"op":"input","sources":[]}'] * first))
        for g in p.circuit.gates(0, p.circuit.size):
            name = g.prim.id
            if name == "Input32_v1":
                continue
            ops, outputs = bodies[name]
            operands = [words[i] for i in g.operands]
            local = list(chain.from_iterable(operands))
            start = len(values)
            for i, (op, src) in enumerate(ops):
                if op == "Input1_v1":
                    require(i < len(local), "unexpected bit input")
                    continue
                require(
                    i == len(local) and all(0 <= j < i for j in src), "noncausal body"
                )
                if op in ("Const1[0x0]_v1", "Const1[0x1]_v1"):
                    local.append(int(op == "Const1[0x1]_v1"))
                    continue
                require(
                    op in ("Not_v1", "And2_v1", "Xor2_v1"),
                    f"unsupported bit operation {op}",
                )
                a = local[src[0]]
                b = 1 if op == "Not_v1" else local[src[1]]
                local.append(len(values))
                if op == "And2_v1":
                    code = "and"
                    ands += 1
                    values.append(values[a] & values[b])
                else:
                    code = "xor"
                    values.append(values[a] ^ values[b])
                out.write(',{"op":"%s","sources":[%d,%d]}' % (code, a, b))
            words[g.index] = [local[i] for i in outputs]
            if name == "F32Fma_v1":
                require(len(values) - start == r["fma_gates"], "MAC size mismatch")
                left, right, acc = operands
                macs.append(
                    dict(
                        word=g.index,
                        gates=list(range(start, len(values))),
                        left=left,
                        right=right,
                        weight=right,
                        accumulator=acc,
                        outputs=words[g.index],
                    )
                )
        outputs = [words[i] for i in p.circuit.root_outputs()]
        require(
            len(values) - first == r["boolean"] and ands == r["ands"],
            "Boolean count mismatch",
        )
        require(
            [m["word"] for m in macs] == [m[0] for m in r["macs"]], "MAC order mismatch"
        )
        for i, wire in enumerate(r["weights"], start=len(r["free"])):
            require(
                [values[j] for j in words[wire]] == columns("words", i),
                "weight mismatch",
            )
        for i, wires in enumerate(outputs):
            require(
                [values[j] for j in wires] == columns("output", i), "output mismatch"
            )
        out.write('],"macs":')
        json.dump(macs, out, separators=(",", ":"))
        out.write(',"outputs":' + json.dumps(list(chain.from_iterable(outputs))) + "}")
    print(
        f"Expanded {len(values) - first} computed gates, {len(macs)} MACs, {len(cases)} cases"
    )
