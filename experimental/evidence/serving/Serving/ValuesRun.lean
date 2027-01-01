module

public import Serving.Arith
public import Serving.Arrays
public import verity.circuits.Traversal
public import Lean.Data.Json

/-! Run a program on lists of inputs and print its outputs.
    Usage: `program-values words|bits|values program.bin cases.json OUTPUTS`. A program on bits has
    Core's Boolean gates. A word is a float32 bit pattern or a count. `values` also runs a program on bits,
    but builds no circuit, so a run of many millions of gates fits in memory. -/
public section
set_option autoImplicit false
open Verity Verity.Serving Verity.Circuit Lean

/-- The outputs of one program on each list of inputs. -/
def values {Op : Nat → Type} [GateCodec Op] {V : Type} [BooleanValue V] (none : V) (eval : ∀ {n}, Op n → (Fin n → V) → V) (read : V → Nat)
    (bytes : ByteArray) (cases : Array (Array V)) (n : Nat) : IO UInt32 := do
  let size := (cases.getD 0 #[]).size
  let some (p : Circuit.Program Op (.axis size) (.axis n)) := Program.deserialize bytes | do
    IO.eprintln "the program file was refused"; return 2
  let ports := List.ofFn (id : Fin n → Fin n)
  for x in cases do
    let some run := p.execute eval ports (fun i => x.getD i.val none) | throw (IO.userError "no execution")
    IO.println <| Json.compress <| Json.mkObj [("gates", toJson (run.circuit.size - size)),
      ("outputs", toJson ((List.ofFn (run.trace ∘ run.circuit.output)).map read))]
  return 0

/-- The outputs of a program on bits, without its circuit. `Arrays.lean` proves they are those of Core's `run`. -/
def boolean (bytes : ByteArray) (cases : Array (Array Bool)) (n : Nat) : IO UInt32 := do
  let some (p : Circuit.Program BoolGate (.axis (cases.getD 0 #[]).size) (.axis n)) := Program.deserialize bytes | do
    IO.eprintln "the program file was refused"; return 2
  let f := p.onArrays BoolGate.eval id false
  for x in cases do
    IO.println <| Json.compress <| Json.mkObj [("outputs", toJson ((f x).map Bool.toNat))]
  return 0

def main (args : List String) : IO UInt32 := do
  let [kind, file, inputs, outputs] := args | throw (.userError "usage: program-values words|bits program.bin cases.json OUTPUTS")
  let cases : Array (Array Json) ← IO.ofExcept (fromJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile inputs))))
  let bytes ← IO.FS.readBinFile file
  if kind == "values" then
    boolean bytes (cases.map (·.map (· == .num 1))) outputs.toNat!
  else if kind == "bits" then
    values (Op := BoolGate) false BoolGate.eval Bool.toNat bytes (cases.map (·.map (· == .num 1))) outputs.toNat!
  else
    let word : Json → Val := fun | .bool b => .flag b | j => .data (j.getNat?.toOption.getD 0)
    values (.data 0) Arith.eval Val.n bytes (cases.map (·.map word)) outputs.toNat!
