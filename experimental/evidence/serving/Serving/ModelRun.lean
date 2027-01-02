module

public import Serving.Arith
public import Serving.Speed
public import Serving.Stops
public import verity.circuits.Serialization
public import Lean.Data.Json

/-! Run a program with the model's arithmetic in it, and compare every output with the expected bits.
    A case can also give the bits that each call of some names should produce.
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
  /-- By name, what each call begins its outputs with, in call order. -/
  made : Array (String × Array (Array Nat))
  /-- Calls by what they are in, with their inputs and outputs. -/
  ports : Option (Array (Array (Nat × Nat) × Array Nat × Array Nat))
  deriving FromJson

/-- Each call's place: the tags it is in, outermost first, and its own, each with its number among the same tag's calls
    in the same place. Calls are listed with each before those inside it. -/
def places (calls : List Call) : Std.HashMap (Array (Nat × Nat)) Call := Id.run do
  let mut out := {}
  let mut seen : Std.HashMap (Array (Nat × Nat) × Nat) Nat := {}
  let mut open' : List (Nat × Array (Nat × Nat)) := []
  for call in calls do
    open' := open'.dropWhile fun (stop, _) => stop ≤ call.start
    let above := (open'.head?.map (·.2)).getD #[]
    let k := seen.getD (above, call.tag) 0
    seen := seen.insert (above, call.tag) (k + 1)
    let here := above.push (call.tag, k)
    out := out.insert here call
    if call.start < call.stop then open' := (call.stop, here) :: open'
  return out

def value (j : Json) : Val :=
  match j with
  | .bool b => .flag b
  | j => .data (j.getNat?.toOption.getD 0)

/-- What can be compared quickly. `main` compares the decisions, and then `Program.execute_iff` gives the rest. -/
def alike (c d : CircuitDescription Arith) : Bool :=
  c.size == d.size && c.tests.map Fin.val == d.tests.map Fin.val && c.calls == d.calls &&
    List.ofFn (Fin.val ∘ c.output) == List.ofFn (Fin.val ∘ d.output)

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
    let inside := c.made.all fun (name, want) =>
      let calls := run.circuit.calls.filter fun call => Serving.tags[call.tag]? == some name
      calls.length == want.size && (calls.zip want.toList).all fun (a, b) => begins a b
    let named := if c.ports.isSome then places run.circuit.calls else {}
    let at' (w : Option Nat) := w.bind fun w => if h : w < run.circuit.size then some (run.trace ⟨w,h⟩).n else none
    let holds (f : Family Nat) (want : Array Nat) :=
      f.count == want.size && (Array.range want.size).all fun i => at' (f.get? i) == want[i]?
    let missed := (c.ports.getD #[]).filter fun (place, ins, outs) =>
      !(named[place]?.any fun call => holds call.inputs ins && holds call.outputs outs)
    let here (f : Family Nat) := (Array.range f.count).filterMap fun i => at' (f.get? i)
    -- The decoder is given no weights. Compare its decisions against execution below.
    let word := lengthened (walkCircuit p ports Arith.known fromBits
      (fun i => if i.val < c.unknown then none else some (input i.val)) (c.advice.toList.map (· == '1')))
    -- The word must be the decisions this execution made, so that it unrolls to this circuit.
    let decided := word.isSome && run.decisionBits? == word
    let unrolled := decided && (word.bind (p.unroll ports)).any fun d => alike d run.circuit
    ok := ok && wrong == 0 && inside && missed.isEmpty && x.size == first.inputs.size && c.outputs.size == first.outputs.size && unrolled
    IO.println <| Json.compress <| Json.mkObj [("outputs", toJson out.length), ("wrong", toJson wrong), ("calls agree", toJson inside),
      ("kernels", toJson (c.ports.getD #[]).size), ("kernels that differ", toJson (missed.map fun (place, _) =>
        (place, named[place]?.map fun (call : Call) => (here call.inputs, here call.outputs)))),
      ("made", toJson (if wrong == 0 then [] else out)),
      ("gates", toJson (run.circuit.size - x.size)), ("tests", toJson run.circuit.tests.length),
      ("advice", toJson c.advice.length), ("unrolls to the same circuit", toJson unrolled),
      ("calls", toJson ((run.circuit.calls.filter (·.tag < Serving.tags.length)).map fun c => (c.tag, c.path)))]
  return if ok then 0 else 1
