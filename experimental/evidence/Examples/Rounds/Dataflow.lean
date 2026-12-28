import evidence.Reference.Schedule
import evidence.Examples.Rounds.Parties
import verity.circuits.Dataflow
import verity.runtime.Runtime
import verity.protocols.Composition

set_option autoImplicit false
namespace Rounds.Examples.Flow
open Verity

open Program (BitOp)

private def flip (i : Fin 3) : Dataflow BitOp GatesOnly (Fin 3) (Fin 1) :=
  .apply .nand (fun _ => i) (.ret fun _ => .inr ())

-- Same graph in both interpretations. Only the chosen input is needed
-- by the protocol. The circuit always contains the two flips and the mux.
private def pick : Dataflow BitOp GatesOnly (Fin 3) (Fin 1) :=
  .cond 0 (flip 1) (flip 2) (.ret Sum.inr)

inductive Input : Inputs where
  | token : Input "P" Unit
  | clock : Input "A" Bool
  | bit (b : Bool) : Input "P" Bool

private def action : ∀ {k}, BitOp k → Action Input k
  | _, .nand => .ofFn "P" (.ask .token) fun _ xs => do
      let a ← selectorBit (some (xs 0))
      let b ← selectorBit (some (xs 1))
      return [!(a && b)]

inductive Event where
  | decision (parties : List Party) (b : Option Bool)
  | request
  | clock
  deriving BEq, Repr

private abbrev Log := StateM (List Event)

private def supply : Provider Input Log :=
  fun {_ _} q => match q with
    | .clock => fun log => (some true, log ++ [.clock])
    | .token => fun log => (some (), log ++ [.request])
    | .bit b => fun log => (some b, log ++ [.request])

private def record (ps : List Party) (b : Option Bool) : Log Unit := modify (· ++ [.decision ps b])

private def run (b x y : Option Message) : Option Message × List Event :=
  let inputs := fun i : Fin 3 => match i.val with | 0 => b | 1 => x | _ => y
  let (out, log) := (runFlow (localOp := fun f => f.elim) pick action supply record inputs).run []
  (out 0,log)

theorem one_request (x : Bool) :
    run (some [true]) (some [x]) none = (some [!x], [.decision ["P"] (some true),.request]) := by
  cases x <;> rfl

theorem no_request :
    run (some [false]) (some [true]) none = (none,[.decision ["P"] (some false)]) ∧
    run none none none = (none,[.decision ["P"] none]) ∧
    run (some [true,false]) none none = (none,[.decision ["P"] none]) := by
  exact ⟨rfl,rfl,rfl⟩

-- Sharing a result is a reference. Repeating the request is observable.
private def fetch : Dataflow (Action Input) WireFn Empty Unit :=
  .apply (n := 0) ⟨"P",.ask (.bit true),fun b _ => some [b]⟩ Fin.elim0 (.ret Sum.inr)

private def twice := fetch.plug (.ret (fun _ : Fin 2 => .inr ()))

theorem shared :
    let (out,log) := (runFlow twice (fun op => op) supply record Empty.elim).run []
    out 0 = some [true] ∧ out 1 = out 0 ∧ log = [.request] := by
  exact ⟨rfl,rfl,rfl⟩

-- The two parties must agree about which one acts. An independent
-- attester runs even on failure and never receives their decision.
private def withAttester : Dataflow (Action Input) WireFn Unit (Fin 2) :=
  let yes : Dataflow (Action Input) WireFn Unit (Fin 1) :=
    .apply (n := 0) ⟨"P",.ask (.bit true),fun b _ => some [b]⟩ Fin.elim0 (.ret fun _ => .inr ())
  let no : Dataflow (Action Input) WireFn Unit (Fin 1) :=
    .apply (n := 0) ⟨"V",.none,fun _ _ => some [false]⟩ Fin.elim0 (.ret fun _ => .inr ())
  .cond () yes no <|
    .apply (n := 0) ⟨"A",.ask .clock,fun t _ => some [t]⟩ Fin.elim0 <|
      .ret fun i => if i.val == 0 then .inl (.inr 0) else .inr ()

private def observe (b : Option Message) :=
  let (out, log) := (runFlow withAttester (fun op => op) supply record (fun _ => b)).run []
  (out 0, out 1, log)

theorem scoped_delivery :
    observe (some [true]) = (some [true], some [true], [.decision ["P","V"] (some true),.request,.clock]) ∧
    observe (some [false]) = (some [false], some [true], [.decision ["P","V"] (some false),.clock]) ∧
    observe none = (none, some [true], [.decision ["P","V"] none,.clock]) := by
  exact ⟨rfl,rfl,rfl⟩

-- A zero-output choice still emits the operations in both arms. It
-- consumes no selector gates.
private def noOutputs : Dataflow BitOp GatesOnly (Fin 3) (Fin 0) :=
  let arm := (flip 1).plug (.ret (O := Fin 0) Fin.elim0)
  .cond 0 arm arm (.ret Fin.elim0)

private def agrees : Bool := Id.run do
  let some empty := noOutputs.circuit | return false
  if empty.size != 5 || empty.outputCount != 0 then return false
  let some d := pick.circuit | return false
  if d.size != 9 || d.outputCount != 1 then return false
  let wires := fun j => (d.query [j]).map fun q => (q.inputs.map Fin.val, q.outputs.map Fin.val)
  if wires 0 != some ([1,1],[3]) || wires 1 != some ([2,2],[4]) ||
      wires 2 != some ([0,0],[5]) || wires 3 != some ([0,3],[6]) ||
      wires 4 != some ([5,4],[7]) || wires 5 != some ([6,7],[8]) || (wires 6).isSome then return false
  let some i := (List.finRange d.outputCount).head? | return false
  for b in [true,false] do
    for x in [true,false] do
      for y in [true,false] do
        let input := fun j : Fin 3 => match j.val with | 0 => b | 1 => x | _ => y
        let z := d.evaluate BitOp.eval (fun j => match j.val with | 0 => b | 1 => x | _ => y) (d.output i)
        -- Use exactly the same graph as a program and as the protocol.
        let p : Program BitOp 3 :=
          (pick.mapOps Program.Node.gate).pipe (Program.output 0 Program.done)
        let some h := Program.execute BitOp.eval true p (fun j => (.privateInput,input j)) [.transmit]
          | return false
        if h.1 != 4 || h.2.work != 3 || h.2.sent != [z] || z != !(if b then x else y) ||
            run (some [b]) (some [x]) (some [y]) != (some [z],[.decision ["P"] (some b),.request]) then
          return false
  return true

-- The selected state updates request a token. Bypasses only carry a wire.
private def loop (n k : Nat) : Bool := Id.run do
  let body : Dataflow BitOp GatesOnly (Fin 1) (Fin 1) := .apply .nand (fun _ => 0) (.ret fun _ => .inr ())
  let test := body.repeatWhen n
  let input := Sum.elim (fun _ => some [false]) (fun i : Fin n => some [decide (i.val < k)])
  let (out, log) := (runFlow (localOp := fun f => f.elim) test action supply record input).run []
  let history := (List.range n).flatMap fun i =>
    if i < k then [Event.decision ["P"] (some true), .request] else [.decision ["P"] (some false)]
  return out 0 == some [k % 2 == 1] && log == history

def exercise : IO Unit := do
  for n in [0,1,2,5,10] do
    for k in [0:n+1] do
      unless loop n k do throw (IO.userError "conditional carry or request count")
  unless agrees && ((flip 1).circuit).isSome && (schedule pick action 3 id).isNone do
    throw (IO.userError "conditional execution")
  let some (sharedBody, sharedOut) := schedule twice (fun op => op) 0 Empty.elim
    | throw (IO.userError "shared result")
  unless sharedBody.length == 1 && sharedOut 0 == sharedOut 1 do
    throw (IO.userError "duplicated shared request")
  -- Exercise the final index of a long scan. Reading it must not
  -- recursively reconstruct all shorter prefixes.
  let many := (flip 1).map 64
  let (out,log) := (runFlow (localOp := fun f => f.elim) many action supply record (fun (i,_) => some [i.val % 3 == 0])).run []
  unless log.length == 64 && (List.finRange 64).all (fun i => out (i,0) == some [i.val % 3 != 0]) do
    throw (IO.userError "long map changed an output or repeated a request")
  let graph : Graph Input 0 :=
    ((fetch.map 3).rewire fun i => Empty.elim i.2).plug <|
      .apply (.all "V") (fun i : Fin 3 => .inr (i,())) (.ret Sum.inr)
  let requests ← IO.mkRef ([] : List Event)
  let provider : Provider Input IO := fun {_ _} request => do
    let (result,events) := (supply request).run (← requests.get)
    requests.set events
    return result
  let sent ← separate graph provider Fin.elim0
  unless sent () == some [true] && (← requests.get) == [Event.request,.request,.request] do
    throw (IO.userError "map through the party runtime")
  for selector in [some [true],some [false],some [],none] do
    requests.set []
    let outputs ← separate withAttester provider (fun _ => selector)
    let (expected,report,log) := observe selector
    unless outputs 0 == expected && outputs 1 == report && (← requests.get) == log.drop 1 do
      throw (IO.userError "party projection changed an arm or the independent attester")
  IO.println "Dataflow passed shared outputs, independent requests and both conditional interpretations"

end Rounds.Examples.Flow
