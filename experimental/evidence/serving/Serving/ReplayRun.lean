module

public import Serving.Arith
public import Serving.Speed
public import Serving.Replay
public import verity.circuits.Serialization
public import Lean.Data.Json

/-! Check vLLM's record of a run block by block, without executing the program.
    Usage: `serving-replay program.bin case.json`. The advice gives the circuit. Each `layer` and `sample` call is a block,
    and all other gates are one more, block 0. The record holds some outputs of each call, by position. It prints
    the blocks that fail. A `lie` changes one recorded value and recomputes everything after it honestly. -/
public section
set_option autoImplicit false
open Verity Verity.Serving Verity.Circuit Lean

structure Case where
  inputs : Array Json
  outputs : Nat
  unknown : Nat
  advice : String
  /-- For each block that is a call: positions in its outputs, and their values. -/
  record : Array (Array (Nat × Nat))
  /-- A block, and which of its recorded values to change. -/
  lies : Array (Nat × Nat) := #[]
  deriving FromJson

def value : Json → Val
  | .bool b => .flag b
  | j => .data (j.getNat?.toOption.getD 0)

/-- Every wire's value when one wire is changed and the rest follow. -/
def follow (d : CircuitDescription Arith) (x : Array Val) (wire : Nat) (v : Val) : Array Val :=
  (List.finRange d.size).foldl (init := #[]) fun vs g => vs.push <|
    if g.val = wire then v else match d.gate g with
      | .input => x.getD g (.data 0)
      | .apply op src => Arith.eval op fun i => vs.getD (src i) (.data 0)

def main (args : List String) : IO UInt32 := do
  let [file, source] := args | throw (.userError "usage: serving-replay program.bin case.json")
  let c : Case ← IO.ofExcept (fromJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile source))))
  let x := c.inputs.map value
  let some (p : Circuit.Program Arith (.axis x.size) (.axis c.outputs)) := Program.deserialize (← IO.FS.readBinFile file) | do
    IO.eprintln "the program file was refused"; return 2
  let ports := List.ofFn (id : Fin c.outputs → Fin c.outputs)
  let some word := lengthened (walkCircuit p ports Arith.known fromBits
      (fun i => if i.val < c.unknown then none else x[i.val]?) (c.advice.toList.map (· == '1'))) | do
    IO.eprintln "the advice was refused"; return 1
  let some ⟨d, settled⟩ := p.unroll ports word | do IO.eprintln "the advice was refused"; return 1
  let calls := (d.calls.filter fun c => Serving.tags[c.tag]?.any (["layer", "sample"].contains ·)).toArray
  unless calls.size == c.record.size do throw (.userError s!"{calls.size} calls, {c.record.size} recorded")
  let block := (calls.zipIdx 1).foldl (init := Array.replicate d.size 0) fun b (call, k) =>
    (List.range' call.start (call.stop - call.start)).foldl (·.set! · k) b
  let gates := (List.finRange d.size).foldl (init := Array.replicate (calls.size + 1) #[]) fun b g =>
    b.modify block[g.val]! (·.push g)
  -- The recorded wires, block by block.
  let wires := (calls.zip c.record).map fun (call, vs) => vs.filterMap fun (i, v) => (call.outputs.get? i).map (·, Val.data v)
  let honest : Std.HashMap Nat Val := wires.foldl (init := ∅) fun m vs => vs.foldl (fun m (w, v) => m.insert w v) m
  let record (values : Std.HashMap Nat Val) : Recorded d Val :=
    ⟨settled, fun g => if h : g < x.size then some x[g] else values[g]?, fun g => block.getD g 0⟩
  let failures (values : Std.HashMap Nat Val) : List Nat :=
    -- The scheduling values are the verifier's own. The other blocks may read them.
    let own := (record values).compute Arith.eval 0 gates[0]!
    let r := record (own.fold (fun m w v => m.insertIfNew w v) values)
    let each := (List.range gates.size).map fun b => Task.spawn fun _ => r.replay Arith.eval b gates[b]!
    (each.zipIdx.filter (!·.1.get)).map (·.2)
  let failed := failures honest
  let lies ← c.lies.mapM fun (b, k) => do
    let some (w, v) := wires[b - 1]?.bind (·[k]?) | throw (.userError "no such value")
    let v := Val.data (v.n ^^^ 1)
    let after := follow d x w v
    let tests := d.tests.all fun t => (settled t).any fun b => after[t.val]? == some (Val.flag b)
    let changed := honest.insert w v
    return Json.mkObj [("block", toJson b), ("same path", toJson tests), ("only this value", toJson (failures changed)),
      ("and all that follows", toJson (failures (changed.map fun w v => after.getD w v)))]
  -- What one replay reads from the record or the inputs.
  let reads (b : Nat) := (gates[b]!.foldl (init := (∅ : Std.HashSet Nat)) fun s g => (d.sources g).foldl (init := s) fun s w =>
    if block[w.val]! == b then s else s.insert w.val).toArray
  let cross := (List.range gates.size).foldl (init := (∅ : Std.HashSet Nat)) fun s b => s.insertMany (reads b)
  IO.println <| Json.compress <| Json.mkObj [("failed", toJson failed), ("gates", toJson (gates.map (·.size))), ("inputs", toJson x.size),
    ("reads", toJson ((List.range gates.size).map fun b => (reads b).size)), ("lies", .arr lies),
    ("recorded", toJson honest.size), ("read again", toJson (cross.filter (block[·]! != 0)).size)]
  return if failed.isEmpty then 0 else 1
