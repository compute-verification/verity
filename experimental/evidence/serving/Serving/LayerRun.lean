module

public import Serving.Arith
public import verity.circuits.Serialization
public import verity.circuits.Traversal
public import Lean.Data.Json

/-! Run a traced model layer on recorded inputs and compare every output bit.
    Usage: `serving-layer program.bin cases.json`. Each case has the inputs and outputs as float32 bit patterns. -/
public section
set_option autoImplicit false
open Verity Verity.Serving Verity.Circuit Lean

def main (args : List String) : IO UInt32 := do
  let [file, cases] := args | throw (.userError "usage: serving-layer program.bin cases.json")
  let j ← IO.ofExcept (Json.parse (← IO.FS.readFile cases))
  let cases : Array (Array Nat × Array Nat) ← IO.ofExcept (fromJson? j)
  let some first := cases[0]? | throw (.userError "no cases")
  let x0 : Array Nat := first.1
  let y0 : Array Nat := first.2
  let bytes ← IO.FS.readBinFile file
  let some (p : Circuit.Program Arith (.axis x0.size) (.axis y0.size)) := Program.deserialize bytes | do
    IO.eprintln "the program file was refused"; return 2
  let mut ok := true
  for (x, y) in cases do
    let ports := List.ofFn (id : Fin y0.size → Fin y0.size)
    let some c := p.execute Arith.eval ports (fun i => .data (x.getD i.val 0)) | throw (.userError "no execution")
    let out := (List.ofFn (c.trace ∘ c.circuit.output)).map Val.n
    let wrong := (out.zip y.toList).countP fun (a, b) => a != b
    -- The circuit follows from the program and the outcomes of its tests, with no numbers supplied.
    let unrolled := match c.advice?.bind (p.unroll ports) with
      | some ⟨d, _⟩ => d.size == c.circuit.size && d.tests.map Fin.val == c.circuit.tests.map Fin.val
      | none => false
    ok := ok && wrong == 0 && x.size == x0.size && y.size == y0.size && unrolled
    IO.println s!"cached {x.back?.getD 0}: {out.length - wrong} of {out.length} outputs equal, {c.circuit.size - x.size} gates, {c.circuit.tests.length} tests, {c.circuit.calls.length} calls, unrolls {unrolled}"
  IO.println s!"{p.definitions} definitions, {bytes.size} bytes"
  return if ok then 0 else 1
