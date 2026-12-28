"""Compile the example programs to Lean and check their costs and addressed bits."""

import os
import subprocess
import tempfile
from itertools import product
from pathlib import Path

from learning.local import Leaf, blocks, learn, majority, number, programs

ROOT = Path(__file__).resolve().parents[3] / "experimental"


def bits(s):
    return "[" + ",".join("true" if b == "1" else "false" for b in s) + "]"


def code(reads, gates, outputs):
    term = "(.result [])"
    for i in reversed(outputs):
        term = f"(.output {i} {term})"
    for i, j in reversed(gates):
        term = f"(.nand {i} {j} {term})"
    return "(.input " * reads + term + ")" * reads


def compile_tree(program):
    # Each child takes the two constants. A selector stays in its parent.
    # Definitions are indexed from the most recently completed child.
    definitions = []

    def visit(prefix):
        if prefix in program:
            leaf = program[prefix]
            outputs = []
            for start, refs in leaf.spans:
                outputs.extend(map(int, number(start) + number(len(refs))))
                outputs.extend(refs)
            return code(leaf.reads, leaf.gates, outputs)
        if not any(p.startswith(prefix) for p in program):
            return "(.result [])"
        indices = []
        for bit in "10":
            body = visit(prefix + bit)
            indices.append(len(definitions))
            definitions.append(f"(2,{body})")
        yes, no = (len(definitions) - 1 - i for i in indices)
        return f"(.input (.cond 2 {yes} {no} [0,1] (.result [])))"

    main = visit("")
    return f"⟨[{','.join(definitions)}],{main}⟩"


def checks():
    yield "import security.Definitions.LocalComplexity"
    yield "open Verity.Program Verity.LocalComplexity"
    gates, outputs = majority(1)
    yield f"def learner : Description := ⟨[],{code(3, gates, outputs)}⟩"
    cases = []
    for y in map("".join, product("01", repeat=3)):
        trace, _ = learn(y)
        yield f"#guard ((U learner.encode {bits(y)}).map fun t => t.2.trace) == some {bits(trace)}"
        cases.append(trace)
    studies = [(name, f, cases) for name, f in programs(len(cases[0]))]
    studies.append(
        (
            "overlap",
            {
                "0": Leaf(1, ((0, (2,)), (2, (2,)))),
                "1": Leaf(1, ((1, (3, 2)),), ((2, 2),)),
            },
            ["101"],
        )
    )
    for name, f, traces in studies:
        yield f"def check_{name} : Description := {compile_tree(f)}"
        for trace in traces:
            for b in blocks(f, trace):
                # Recover the maximal spans from the selected positions independently.
                spans = []
                i = 0
                while i < len(trace):
                    start = i
                    while b.mask & (1 << i):
                        i += 1
                    if i > start:
                        spans.append(f"⟨{start}, {bits(trace[start:i])}⟩")
                    i += 1
                yield (
                    f"#guard ((U check_{name}.encode {bits(b.x)}).map fun t => "
                    f"(t.2.work, t.2.sent)) == some ({b.work}, encode [{','.join(spans)}])"
                )


def main():
    with tempfile.TemporaryDirectory() as tmp:

        def lean(*args, source=None):
            subprocess.run(
                ["lean", "-j1", "-DwarningAsError=true", *args],
                check=True,
                text=True,
                input=source,
                cwd=ROOT,
                env=dict(os.environ, LEAN_PATH=tmp),
            )

        for name in (
            "verity/circuits/Description",
            "verity/protocols/Message",
            "verity/Dataflow",
            "verity/circuits/Program",
            "verity/circuits/ProgramCode",
            "security/Definitions/Computation",
            "security/Definitions/LocalComplexity",
        ):
            out = Path(tmp) / (name + ".olean")
            out.parent.mkdir(exist_ok=True, parents=True)
            lean("-o", str(out), name + ".lean")
        source = "\n".join(checks())
        lean("--stdin", source=source)
        print(f"Lean checked {source.count('#guard')} traces and block executions")


if __name__ == "__main__":
    main()
