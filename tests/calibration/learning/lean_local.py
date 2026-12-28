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


def code(reads, gates, outputs, depth=0):
    def wire(i):
        return str(i if i < 2 else i + depth)

    term = ".halt"
    for i in reversed(outputs):
        term = f"(.send {wire(i)} {term})"
    for refs in reversed(gates):
        op = {1: "copy", 2: "nand", 3: "select"}[len(refs)]
        args = wire(refs[-1])
        for j in reversed(range(len(refs) - 1)):
            args = f"if _i == {j} then {wire(refs[j])} else {args}"
        term = f"(.compute .{op} (fun _i => {args}) {term})"
    return "(.receive .external " * reads + term + ")" * reads


def compile_tree(program, prefix=""):
    if prefix in program:
        leaf = program[prefix]
        outputs = []
        for start, refs in leaf.spans:
            outputs.extend(map(int, number(start) + number(len(refs))))
            outputs.extend(refs)
        return code(leaf.reads, leaf.gates, outputs, len(prefix))
    if not any(p.startswith(prefix) for p in program):
        return ".halt"
    yes, no = (compile_tree(program, prefix + b) for b in "10")
    return f"(.receive .external (.branch {len(prefix) + 2} {yes} {no}))"


def checks():
    yield "import security.Definitions.LocalComplexity"
    yield "open Verity.Program Verity.LocalComplexity"
    gates, outputs = majority(1)
    yield f"def learner : Boolean := {code(3, gates, outputs)}"
    cases = []
    for y in map("".join, product("01", repeat=3)):
        trace, _ = learn(y)
        yield f"#guard ((learner.run {bits(y)}).map fun t => t.2.trace) == some {bits(trace)}"
        cases.append(trace)
    studies = [(name, f, cases) for name, f in programs(9)]
    studies.append(
        (
            "overlap",
            {
                "0": Leaf(1, ((0, (2,)), (2, (2,)))),
                "1": Leaf(1, ((1, (4, 2)),), ((2, 2), (3,))),
            },
            ["101"],
        )
    )
    for name, f, traces in studies:
        yield f"def check_{name} : Boolean := {compile_tree(f)}"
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
                    f"#guard ((check_{name}.run {bits(b.x)}).map fun t => "
                    f"(t.2.operations, t.2.sent)) == some ({b.work}, encode [{','.join(spans)}])"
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
            "security/Definitions/Computation",
            "security/Definitions/Boolean",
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
