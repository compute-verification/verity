module

public import Serving.Arith
public import Serving.Speed
public import Serving.Stops
public import verity.circuits.Serialization
public import Lean.Data.Json

/-! Run a program with the model's arithmetic in it, and compare every output with the expected bits.
    A case can also give the bits that each `layer` call should produce.
    Usage: `serving-model program.bin cases.json`. A number is a float32 bit pattern or a count. The first `unknown`
    inputs are hidden from the decoder, which gets the rest and the advice. It prints one JSON line per case. -/
public section
set_option autoImplicit false
open Verity Verity.Serving Verity.Circuit Lean

structure Case where
  inputs : Array Json
  outputs : Array Nat
  unknown : Nat
  advice : String
  /-- What each `layer` call begins its outputs with, in call order. -/
  layers : Option (Array (Array Nat)) := none
  deriving FromJson

def value (j : Json) : Val :=
  match j with
  | .bool b => .flag b
  | j => .data (j.getNat?.toOption.getD 0)

def same (c d : CircuitDescription Arith) : Bool :=
  let gate (c : CircuitDescription Arith) (i : Nat) : Option (Option (Nat × Nat × List Nat)) :=
    if h : i < c.size then some <| match c.gate ⟨i,h⟩ with
      | .input => none
      | .apply (arity := a) op src => some (a, op.code, List.ofFn (Fin.val ∘ src))
    else none
  c.size == d.size && c.tests.map Fin.val == d.tests.map Fin.val && c.calls == d.calls &&
    List.ofFn (Fin.val ∘ c.output) == List.ofFn (Fin.val ∘ d.output) && (List.range c.size).all fun i => gate c i == gate d i

def main (args : List String) : IO UInt32 := do
  let [file, cases] := args | throw (.userError "usage: serving-model program.bin cases.json")
  let j ← IO.ofExcept (Json.parse (← IO.FS.readFile cases))
  let cases : Array Case ← IO.ofExcept (fromJson? j)
  let some (first : Case) := cases[0]? | throw (.userError "no cases")
  let bytes ← IO.FS.readBinFile file
  let some (p : Circuit.Program Arith (.axis first.inputs.size) (.axis first.outputs.size)) := Program.deserialize bytes | do
    IO.eprintln "the program file was refused"; return 2
  let ports := List.ofFn (id : Fin first.outputs.size → Fin first.outputs.size)
  let mut ok := true
  for c in cases do
    let x := c.inputs.map value
    let input (i : Nat) : Val := x.getD i (.data 0)
    let some run := p.execute Arith.eval ports (fun i => input i.val) | throw (.userError "no execution")
    let out := (List.ofFn (run.trace ∘ run.circuit.output)).map Val.n
    let wrong := (out.zip c.outputs.toList).countP fun (a, b) => a != b
    let begins (call : Call) (want : Array Nat) : Bool := (Array.range want.size).all fun i =>
      ((call.outputs.get? i).bind fun w => if h : w < run.circuit.size then some (run.trace ⟨w,h⟩).n else none) == want[i]?
    let made := run.circuit.calls.filter fun call => Serving.tags[call.tag]? == some "layer"
    let inside := c.layers.all fun want => made.length == want.size && (made.zip want.toList).all fun (a, b) => begins a b
    -- The decoder is given no weights. Core's unrolling checks the word it makes.
    let word := lengthened (walkCircuit p ports Arith.known fromBits
      (fun i => if i.val < c.unknown then none else some (input i.val)) (c.advice.toList.map (· == '1')))
    let unrolled := (word.bind (p.unroll ports)).any fun ⟨d, _⟩ => same d run.circuit
    ok := ok && wrong == 0 && inside && x.size == first.inputs.size && c.outputs.size == first.outputs.size && unrolled
    IO.println <| Json.compress <| Json.mkObj [("outputs", toJson out.length), ("wrong", toJson wrong), ("layers agree", toJson inside),
      ("gates", toJson (run.circuit.size - x.size)), ("tests", toJson run.circuit.tests.length),
      ("advice", toJson c.advice.length), ("unrolls to the same circuit", toJson unrolled),
      ("calls", toJson ((run.circuit.calls.filter (·.tag < Serving.tags.length)).map fun c => (c.tag, c.path)))]
  return if ok then 0 else 1
