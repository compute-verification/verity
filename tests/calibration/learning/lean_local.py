"""Compile the example programs to Lean and check their costs and addressed bits."""

from itertools import product

from learning.lean import checked
from learning.local import Leaf, blocks, learn, majority, number, optimum, programs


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


def spans(trace, block):
    """Recover maximal spans independently from the positions a block covers."""
    out = []
    i = 0
    while i < len(trace):
        start = i
        while block.mask & (1 << i):
            i += 1
        if i > start:
            out.append(f"⟨{start}, {bits(trace[start:i])}⟩")
        i += 1
    return "[" + ",".join(out) + "]"


def check_cover(name, trace, candidates, c, k):
    """Ask the kernel for a proof at the exact cost reported by the optimizer."""
    cost, selected = optimum(len(trace), candidates, c, k)
    claim = f"sumK_le check_{name} {c}" if k is None else f"N_le check_{name} {c} {k}"
    yield f"example : {claim} {bits(trace)} {cost} := by"
    entries = ",".join(f"({spans(trace, b)},{len(b.x)})" for b in selected)
    price = "by decide" if k is None else "by simp, by decide"
    yield f"  refine ⟨[{entries}], ⟨by decide +kernel, ?_⟩, {price}⟩"
    yield "  simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]"
    for i, b in enumerate(selected):
        if i + 1 < len(selected):
            yield "  refine ⟨?_, ?_⟩"
        yield f"  · exact ⟨by simp [valid,List.extract], checked {bits(b.x)} (by decide) (by decide +kernel)⟩"


def checks():
    yield "import security.Definitions.LocalComplexity"
    yield "import Task"
    yield "open Verity.Program Verity.LocalComplexity"
    gates, outputs = majority(3)
    yield f"def straight : Description := ⟨[],{code(9, gates, outputs)}⟩"
    # The task reads the empty advice frame after the two constants and
    # sends a framed answer. Match every other wire, including unused ones.
    yield """
private theorem checked {F : Description} {c k : Nat} {y : Word} (x : Word)
    (len : x.length ≤ k)
    (run : (match F.run x with
      | some h => h.2.work ≤ c && h.2.sent == y
      | none => false) = true) : K_le F c y k := by
  cases step : F.run x with
  | none => simp [step] at run
  | some h =>
    simp [step] at run
    exact ⟨x,len,h,step,run.1,run.2⟩

open Verity.InputComplexity in
#guard Learning.draws.length == 512 && Learning.draws.all fun x =>
  match straight.run x, Learning.whole.run (frame [] ++ x) with
  | some t, some h =>
    h.2.trace == t.2.trace.take 2 ++ frame [] ++ t.2.trace.drop 2 &&
    h.2.sent == frame t.2.sent && Learning.success x t.2.sent &&
    h.2.work == t.2.work + (number t.2.sent.length).length &&
    match runWithin Learning.triple ⟨10,4,30,12⟩ [[],[],[]] (Learning.triples x) with
    | some r => r.output == t.2.sent && decide (r.cost = ⟨10,4,30,12⟩)
    | none => false
  | _, _ => false
"""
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
                yield (
                    f"#guard ((U check_{name}.encode {bits(b.x)}).map fun t => "
                    f"(t.2.work, t.2.sent)) == some ({b.work}, encode {spans(trace, b)})"
                )
        if name in ("literal", "replay"):
            trace, _ = learn("101")
            candidates = list(blocks(f, trace))
            for c in (17, 20, 26):
                for k in (None, 8):
                    yield from check_cover(name, trace, candidates, c, k)


def main():
    with checked("security.Definitions.LocalComplexity", "Task") as lean:
        source = "\n".join(checks())
        lean("--stdin", source=source)
        print(
            f"Lean proved {source.count('example :')} cover bounds at the reported costs"
        )
        print("Lean checked all 512 datasets against both input layouts")
        print(f"Lean checked {source.count('#guard') - 1} traces and block executions")


if __name__ == "__main__":
    main()
