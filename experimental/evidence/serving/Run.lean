module

public import evidence.serving.Stops
public import evidence.serving.Fast
public import evidence.serving.Speed
public import verity.circuits.Serialization
public import Lean.Data.Json

/-! Load a program file, rebuild a recorded vLLM run with Core's `unroll`, then check it against Core's `execute`.
    `serving load program.bin requests positions steps` only reads the file and writes it back.
    Usage: `serving program.bin case.json out.json`. With `-` in place of the file, run the Lean scheduler. See README.md. -/
public section
set_option autoImplicit false
open Verity Verity.Serving Lean Dataflow

def showOp {n : Nat} : Op n → Json
  | .flag b => .arr #["const", toJson b.toNat]
  | .const k => .arr #["const", toJson k]
  | .ceilDiv k => .arr #["ceilDiv", toJson k]
  | .bit j => .arr #["bit", toJson j]
  | .and => "and" | .add => "add" | .sub => "sub" | .min => "min" | .lt => "lt" | .eq => "eq"
  | .embed => "embed" | .kv => "kv" | .attn0 => "attn0" | .attn => "attn" | .mlp => "mlp" | .sample => "sample"

/-- Every gate with its sources, then every test in order, then every output. Inputs come first in the numbering. -/
def showCircuit (d : CircuitDescription Op) : Array Json := Id.run do
  let mut out := #[]
  for i in List.finRange d.size do
    match d.gate i with
    | .input => pure ()
    | .apply op a => out := out.push <| .arr ((#["gate", toJson i.val, showOp op] : Array Json) ++
        Array.ofFn fun j => toJson (a j).val)
  for i in d.tests do out := out.push (.arr #["test", toJson i.val])
  for i in Array.ofFn d.output do out := out.push (.arr #["output", toJson i.val])
  return out

def showCall (c : Call) : Json :=
  .mkObj [("name", toJson (tags.getD c.tag "?")), ("path", toJson c.path), ("start", toJson c.start), ("stop", toJson c.stop),
    ("inputs", ports c.inputs), ("outputs", ports c.outputs)]
where
  /-- The wires of a narrow call. A wide one gives its width. -/
  ports (f : Family Nat) : Json := if f.count ≤ 200 then toJson f.toList else toJson f.count

/-- The k-th call with this name inside another call. A call's path extends the path of every call around it. -/
def inside (d : CircuitDescription Op) (outer : List Nat) (name : String) (k : Nat) : Option Call :=
  (d.calls.filter fun c => tags[c.tag]? == some name && outer.isPrefixOf c.path)[k]?

/-- Follow names inward: step 3, row 0, token 1, layer 1. -/
def find (d : CircuitDescription Op) : List (String × Nat) → (outer : Option Call := none) → Option Call
  | [], c => c
  | (name, k) :: rest, c => do find d rest (some (← inside d ((c.map (·.path)).getD []) name k))

def get (α : Type) [FromJson α] (j : Json) (k : String) : IO α := IO.ofExcept (j.getObjValAs? α k)
def need {α : Type} (what : String) : Option α → IO α
  | some a => pure a
  | none => throw (.userError what)

/-- The interface of the scheduler, as `scheduler.py` declares it. For each request: a prompt, its length, the
    limit and the stop token. Then who has arrived by each step. The outputs are the token rings. -/
abbrev Inputs (requests positions steps : Nat) : Circuit.Shape :=
  .sum (.prod (.axis requests) (.sum (.axis positions) (.sum (.axis 1) (.sum (.axis 1) (.axis 1)))))
    (.prod (.axis steps) (.axis requests))
abbrev Outputs (requests positions : Nat) : Circuit.Shape := .prod (.axis requests) (.axis positions)

/-- A program, however it was written, as Core runs it. -/
structure Subject where
  inputs : Nat
  execute : (∀ {k}, Op k → (Fin k → Val) → Val) → (Fin inputs → Val) → Option (Computation Op Val)
  unroll : Program.Word → Option (Σ d : CircuitDescription Op, d.PartialTrace)
  lengthen : Program.Word → Option Program.Word
  fromStops : Source Op Val Program.Word → (Fin inputs → Val) → Program.Word → Option Unit

/-- Hold a source's answers to a full word. Stop at the first that differs. -/
def matching (next : Source Op Val Unit) : Source Op Val Program.Word := fun h i known w =>
  match next h i known (), w with
  | some (b, ()), b' :: w => if b = b' then some (b, w) else none
  | _, _ => none

def knownControl : ∀ {k}, Op k → (Fin k → Option Val) → Option Val := Op.known (fun _ => 0) Op.control

def ofFile {I O : Circuit.Shape} (p : Circuit.Program Op I O) : Subject :=
  let outs := List.ofFn O.order.name
  ⟨I.width, fun e x => Speed.execute p outs e (x ∘ I.order.index), Speed.unroll p outs,
    fun a => lengthened (Speed.walk p outs knownControl fromBits (fun _ => none) a),
    fun next x w => (Speed.walk p outs knownControl next (fun i => some (x i)) w).bind fun (_, w) => guard w.isEmpty⟩

def ofLean (c : Config) : Subject :=
  ⟨_, fun e => fastExecute e c, fastUnroll c, fun a => lengthened (fastWalk knownControl fromBits c (fun _ => none) a),
    fun next x w => (fastWalk knownControl next c (fun i => some (x i)) w).bind fun (_, w) => guard w.isEmpty⟩

def main (args : List String) : IO UInt32 := do
  if let ["load", file, requests, positions, steps] := args then
    let bytes ← IO.FS.readBinFile file
    let some p := (Circuit.Program.deserialize bytes : Option (Circuit.Program Op
        (Inputs requests.toNat! positions.toNat! steps.toNat!) (Outputs requests.toNat! positions.toNat!))) | do
      IO.eprintln "the program file was refused"; return 2
    IO.println s!"{p.definitions} definitions, {bytes.size} bytes"
    return if p.serialize == bytes then 0 else 1
  let [file, source, target] := args | throw (.userError "usage: serving program.bin case.json out.json")
  let j ← IO.ofExcept (Json.parse (← IO.FS.readFile source))
  let (requests, positions, steps) := (← get Nat j "requests", ← get Nat j "positions", ← get Nat j "steps")
  let p ← if file == "-" then pure <| ofLean {
      q := requests - 1, l := positions - 1, n := (← get Nat j "layers") - 1, steps, budget := ← get Nat j "budget", maxRunning := ← get Nat j "max_running",
      blocks := ← get Nat j "blocks", blockSize := ← get Nat j "block_size", threshold := ← get Nat j "threshold" }
    else match (Circuit.Program.deserialize (← IO.FS.readBinFile file) :
        Option (Circuit.Program Op (Inputs requests positions steps) (Outputs requests positions))) with
      | some p => pure (ofFile p)
      | none => IO.eprintln "the program file was refused"; return 2
  -- 1. The trace's advice, lengthened to a bit per test, then Core's unroll. No prompt, token or length is supplied.
  let advice := (← get String j "advice").toList.map (· == '1')
  let some word := p.lengthen advice | do IO.eprintln "the advice was refused"; return 1
  let some ⟨d, f⟩ := p.unroll word | do IO.eprintln "the advice was refused"; return 1
  let unrolled := showCircuit d
  -- 2. Core's execute on the recorded inputs, with the recorded samples as the model.
  let table : Std.HashMap (List Nat) Nat :=
    (← get (Array (Array Nat × Nat)) j "samples").foldl (fun t (k,v) => t.insert k.toList v) {}
  let oracle := fun k => table.getD k 1000000007
  let values ← (← get (Array Json) j "inputs").mapM fun v => match v with
    | .bool b => pure (Val.flag b)
    | v => return Val.data (← IO.ofExcept (fromJson? v))
  unless values.size = p.inputs do throw (.userError s!"the program has {p.inputs} inputs, not {values.size}")
  let x : Fin p.inputs → Val := fun i => values.getD i.val (.data 0)
  let C ← need "the recorded inputs do not execute" (p.execute (Op.eval oracle) x)
  let same := showCircuit C.circuit == unrolled
  let decided := C.advice? == some word && (d.tests.map f).all (·.isSome)
  -- 3. One stop position per request, with every input known.
  let owners ← get (Array (Option Nat)) j "owners"
  let limits ← get (List Nat) j "limits"
  let short := encodeStops limits (← get (List Nat) j "stops")
  let recovers (a : List Bool) : Bool := ((decodeStops limits a).bind fun stops =>
    p.fromStops (matching (fromStops (fun i => owners.getD i none) stops)) x word).isSome
  let stops := recovers short
  -- A different word cannot give this circuit with the recorded outcomes.
  let tries := (List.range short.length).map fun i => Task.spawn fun _ => recovers (short.modify i (!·))
  let wrong := (tries.filter (·.get)).length
  -- 4. One layer of one step, by name.
  let path ← get (List (String × Nat)) j "find"
  IO.FS.writeFile target <| (Json.mkObj [("execution_equals_unrolling", toJson same), ("decisions_agree", toJson decided),
    ("stops_recover_the_advice", toJson stops), ("changed_stops_accepted", toJson wrong), ("events", .arr unrolled),
    ("inputs", toJson p.inputs), ("found", ((find d path).map showCall).getD .null),
    ("calls", .arr (d.calls.map showCall).toArray)]).compress
  IO.println s!"tests {word.length}  calls {d.calls.length}  advice from the trace {advice.length}  stop positions {short.length}"
  return if same && decided && stops && wrong == 0 then 0 else 1
