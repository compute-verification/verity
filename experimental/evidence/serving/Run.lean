module

public import evidence.serving.Stops
public import evidence.serving.Fast
public import Lean.Data.Json

/-! Rebuild a recorded vLLM run with Core's `unroll`, then check it against Core's `execute`.
    Usage: `serving case.json out.json [levels]`. See README.md. -/
public section
set_option autoImplicit false
open Verity Verity.Serving Lean Dataflow

def showOp {n : Nat} : Op n → Json
  | .flag b => .arr #["const", toJson b.toNat]
  | .const k => .arr #["const", toJson k]
  | .ceilDiv k => .arr #["ceilDiv", toJson k]
  | .bit j => .arr #["bit", toJson j]
  | .and => "and" | .add => "add" | .sub => "sub" | .min => "min" | .lt => "lt" | .eq => "eq" | .eos => "eos"
  | .embed => "embed" | .kv => "kv" | .attn0 => "attn0" | .attn => "attn" | .mlp => "mlp" | .sample => "sample"

/-- Gates are numbered from zero after the inputs, which are shown by name. -/
def showWire (c : Config) (i : Nat) : Json :=
  if h : i < Numbering.size (Input c) then
    match (Numbering.name ⟨i, h⟩ : Input c) with
    | .prompt q p => .arr #["prompt", toJson q.val, toJson p.val]
    | .length q => .arr #["length", toJson q.val]
    | .limit q => .arr #["limit", toJson q.val]
    | .arrived t q => .arr #["arrived", toJson t.val, toJson q.val]
  else toJson (i - Numbering.size (Input c))

/-- Every gate with its sources, then every test in order, then every output. -/
def showCircuit (c : Config) (d : CircuitDescription Op) : Array Json := Id.run do
  let mut out := #[]
  for i in List.finRange d.size do
    match d.gate i with
    | .input => pure ()
    | .apply op a => out := out.push <| .arr ((#["gate", showWire c i, showOp op] : Array Json) ++
        Array.ofFn fun j => showWire c (a j).val)
  for i in d.tests do out := out.push (.arr #["test", showWire c i])
  for i in Array.ofFn d.output do out := out.push (.arr #["output", showWire c i])
  return out

def get (α : Type) [FromJson α] (j : Json) (k : String) : IO α := IO.ofExcept (j.getObjValAs? α k)
def need {α : Type} (what : String) : Option α → IO α
  | some a => pure a
  | none => throw (.userError what)

def main (args : List String) : IO UInt32 := do
  let source :: target :: rest := args | throw (.userError "usage: serving case.json out.json [levels]")
  let j ← IO.ofExcept (Json.parse (← IO.FS.readFile source))
  let c : Config := {
    q := (← get Nat j "requests") - 1, l := (← get Nat j "positions") - 1, n := (← get Nat j "layers") - 1,
    steps := ← get Nat j "steps", budget := ← get Nat j "budget", maxRunning := ← get Nat j "max_running",
    blocks := ← get Nat j "blocks", blockSize := ← get Nat j "block_size", threshold := ← get Nat j "threshold" }
  -- 1. The trace's advice, lengthened to a bit per test, then Core's unroll. No prompt, token or length is supplied.
  let control : ∀ {k}, Op k → (Fin k → Option Val) → Option Val := Op.known (fun _ => 0) 0 Op.control
  let advice := (← get String j "advice").toList.map (· == '1')
  let lengthen (pub) (a : List Bool) := lengthened (fastWalk control fromBits c pub a)
  let shorten (known : ∀ {k}, Op k → (Fin k → Option Val) → Option Val) (pub) (a : List Bool) :=
    shortened (fastWalk known toBits c pub (a, []))
  let some word := lengthen (fun _ => none) advice | do IO.eprintln "the advice was refused"; return 1
  let some ⟨d, f⟩ := fastUnroll c word | do IO.eprintln "the advice was refused"; return 1
  let unrolled := showCircuit c d
  -- 2. Core's execute on the recorded inputs, with the recorded samples as the model.
  let prompts ← get (Array (Array Nat)) j "prompts"
  let limits ← get (Array Nat) j "limits"
  let arrivals ← get (Array Nat) j "arrivals"
  let table : Std.HashMap (List Nat) Nat :=
    (← get (Array (Array Nat × Nat)) j "samples").foldl (fun t (k,v) => t.insert k.toList v) {}
  let oracle := fun k => table.getD k 1000000007
  let stop ← get Nat j "eos"
  let input : Input c → Val := fun
    | .prompt q p => .data ((prompts.getD q.val #[]).getD p.val 0)
    | .length q => .data (prompts.getD q.val #[]).size
    | .limit q => .data (limits.getD q.val 0)
    | .arrived t q => .flag (arrivals.getD q.val c.steps ≤ t.val)
  let x := fun i => input (Numbering.name i)
  let C ← need "the recorded inputs do not execute" (fastExecute (Op.eval oracle stop) c x)
  let same := showCircuit c C.circuit == unrolled
  let decided := C.advice? == some word && (d.tests.map f).all (·.isSome)
  -- 3. One stop position per request, with every input known.
  let first ← get (Array Nat) j "stops"
  let limit (q : Fin (c.q+1)) := limits.getD q.val 0 - (prompts.getD q.val #[]).size
  let short := encodeStops limit fun q => first.getD q.val 0
  let decode (a : List Bool) := do
    let (full, _) ← fastWalk control (fromStops (← decodeStops limit a)) c (fun i => some (x i)) ()
    pure full
  let stops := decode short == some word
  let separate ← need "shorten" (shorten control (fun i => some (x i)) word)
  -- A different word cannot give this circuit with the recorded outcomes.
  let tries := (List.range short.length).map fun i => Task.spawn fun _ => decode (short.modify i (!·)) == some word
  let wrong := (tries.filter (·.get)).length
  let pooled := (List.finRange (c.q+1)).foldl (fun n q => n * (limit q + 1)) 1
  IO.FS.writeFile target <| (Json.mkObj [("execution_equals_unrolling", toJson same), ("decisions_agree", toJson decided),
    ("stops_recover_the_advice", toJson stops), ("changed_stops_accepted", toJson wrong),
    ("events", .arr unrolled)]).compress
  IO.println s!"tests {word.length}  advice from the trace {advice.length}  separate stop bits {separate.length}  stop positions {short.length} (together {positionBits (pooled - 1)})"
  if !rest.isEmpty then
    let levels : List (String × (Input c → Bool)) := [("nothing", fun _ => false),
      ("arrivals", fun | .arrived .. => true | _ => false), ("lengths", fun | .length _ | .limit _ => true | _ => false),
      ("arrivals and lengths", fun | .prompt .. => false | _ => true), ("every input", fun _ => true)]
    for (name, pub) in levels do
      let known := fun i => let n := Numbering.name i; if pub n then some (input n) else none
      let a ← need "shorten" (shorten control known word)
      IO.println s!"decoder knows {name}: {a.length} bits, full advice recovered: {lengthen known a == some word}"
    let a ← need "shorten" (shorten (Op.known oracle stop fun _ => true) (fun i => some (x i)) word)
    IO.println s!"decoder knows every input and runs the model: {a.length} bits"
  return if same && decided && stops && wrong == 0 then 0 else 1
