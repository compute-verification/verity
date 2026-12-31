module

public import Serving.Arith
public import verity.circuits.Traversal
public import Lean.Data.Json

/-! Run a program on given inputs and print its outputs.
    Usage: `program-values program.bin inputs.json OUTPUTS`. A number is a float32 bit pattern or a count. -/
public section
set_option autoImplicit false
open Verity Verity.Serving Verity.Circuit Lean

def main (args : List String) : IO UInt32 := do
  let [file, inputs, outputs] := args | throw (.userError "usage: program-values program.bin inputs.json OUTPUTS")
  let x : Array Json ← IO.ofExcept (fromJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile inputs))))
  let x := x.map fun | .bool b => Val.flag b | j => .data (j.getNat?.toOption.getD 0)
  let n := outputs.toNat!
  let some (p : Circuit.Program Arith (.axis x.size) (.axis n)) := Program.deserialize (← IO.FS.readBinFile file) | do
    IO.eprintln "the program file was refused"; return 2
  let ports := List.ofFn (id : Fin n → Fin n)
  let input (i : Nat) : Val := x.getD i (.data 0)
  let some run := p.execute Arith.eval ports (fun i => input i.val) | throw (IO.userError "no execution")
  IO.println <| Json.compress <| Json.mkObj [("gates", toJson (run.circuit.size - x.size)),
    ("outputs", toJson ((List.ofFn (run.trace ∘ run.circuit.output)).map Val.n))]
  return 0
