module

public import evidence.Reference.Schedule
public import evidence.Examples.Rounds.Parties
public import verity.circuits.Dataflow
public import verity.runtime.Runtime
public import verity.runtime.Endpoint
public import verity.protocols.proof.Recursion
public import verity.protocols.Composition
meta import evidence.Reference.Schedule
meta import evidence.Examples.Rounds.Parties
meta import verity.circuits.Dataflow
meta import verity.runtime.Runtime
meta import verity.protocols.proof.Recursion
meta import verity.protocols.Composition

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Rounds.Examples.Flow
open Verity

open Program (BitOp)

private def flip (i : Fin 3) : Dataflow (Instruction BitOp GatesOnly) (Fin 3) (Fin 1) :=
  .letOp (.action .nand) (fun _ => i) (.ret fun _ => .inr ())

-- Same graph in both interpretations. Only the chosen input is needed
-- by the protocol. The circuit always contains the two flips and the mux.
private def pick : Dataflow (Instruction BitOp GatesOnly) (Fin 3) (Fin 1) :=
  .branch 0 (flip 1) (flip 2)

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
private def fetch : Protocol Input 0 :=
  .atom (.action ⟨"P",.ask (.bit true),fun b _ => some [b]⟩)

private def twice := (Dataflow.ret fun _ : Fin 2 => ()).comp fetch

theorem shared :
    let (out,log) := (runFlow twice (fun op => op) supply record Fin.elim0).run []
    out 0 = some [true] ∧ out 1 = out 0 ∧ log = [.request] := by
  exact ⟨rfl,rfl,rfl⟩

-- The two parties must agree about which one acts. An independent
-- attester runs even on failure and never receives their decision.
private def withAttester : Dataflow (Instruction (Action Input) WireFn) Unit (Fin 2) :=
  let arm (g : Protocol Input 0) : Dataflow (Instruction (Action Input) WireFn) Unit (Fin 1) :=
    (Dataflow.ret fun _ => ()).comp (g.rewire Fin.elim0)
  let no : Protocol Input 0 := .atom (.action ⟨"V",.none,fun _ _ => some [false]⟩)
  let choice := Dataflow.branch () (arm fetch) (arm no)
  let clock : Protocol Input 0 := .atom (.action ⟨"A",.ask .clock,fun t _ => some [t]⟩)
  let pair : Dataflow (Instruction (Action Input) WireFn) (Fin 1 ⊕ Unit) (Fin 2) := .ret #v[.inl 0,.inr ()].get
  pair.comp ((clock.rewire Fin.elim0).withInput.comp choice)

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
private def noOutputs : Dataflow (Instruction BitOp GatesOnly) (Fin 3) (Fin 0) :=
  let arm := (Dataflow.ret Fin.elim0).comp (flip 1)
  .branch 0 arm arm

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
          (Program.output 0 Program.done).comp (pick.mapActions Program.Node.gate)
        let some h := Program.execute BitOp.eval true p (fun j => (.privateInput,input j)) [.transmit]
          | return false
        if h.1 != 4 || h.2.work != 3 || h.2.sent != [z] || z != !(if b then x else y) ||
            run (some [b]) (some [x]) (some [y]) != (some [z],[.decision ["P"] (some b),.request]) then
          return false
  return true

-- The selected state updates request a token. Bypasses only carry a wire.
private def loop (n k : Nat) : Bool := Id.run do
  let body : Dataflow (Instruction BitOp GatesOnly) (Fin 1) (Fin 1) := .letOp (.action .nand) (fun _ => 0) (.ret fun _ => .inr ())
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
  let some (sharedBody, sharedOut) := schedule twice (fun op => op) 0 Fin.elim0
    | throw (IO.userError "shared result")
  unless sharedBody.length == 1 && sharedOut 0 == sharedOut 1 do
    throw (IO.userError "duplicated shared request")
  -- Exercise the final index of a long scan. Reading it must not
  -- recursively reconstruct all shorter prefixes.
  let many := (flip 1).map 64
  let (out,log) := (runFlow (localOp := fun f => f.elim) many action supply record (fun (i,_) => some [i.val % 3 == 0])).run []
  unless log.length == 64 && (List.finRange 64).all (fun i => out (i,0) == some [i.val % 3 != 0]) do
    throw (IO.userError "long map changed an output or repeated a request")
  let check : Protocol Input 3 := .atom (.action (.all "V"))
  let graph : Protocol Input 0 :=
    (check.rewire fun i => (i,())).comp ((fetch.map 3).rewire Prod.snd)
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

namespace Named
universe u

inductive Output | useful | response

instance : Dataflow.Numbering Output where
  size := 2
  index | .useful => 0 | .response => 1
  name i := if i == 0 then .useful else .response
  name_index o := by cases o <;> rfl
  index_name i := by
    have : i = 0 ∨ i = 1 := by omega
    rcases this with h | h <;> subst i <;> rfl

-- A control bit and two data wires. The choice swaps their roles.
def choosePair {Op : Type → Type → Type u} :
    Dataflow Op (Fin 3) Output :=
  let left := Dataflow.ret fun | Output.useful => (1 : Fin 3) | .response => 2
  let right := Dataflow.ret fun | Output.useful => (2 : Fin 3) | .response => 1
  Dataflow.branch 0 left right

namespace Circuit
open Program
def graph : Dataflow (Instruction BitOp GatesOnly) (Fin 3) (Fin 2) :=
  (Dataflow.ret #v[Output.response, Output.useful].get).comp choosePair

def check (b x y : Bool) : Bool := Id.run do
  let some c := graph.circuit | return false
  let input := #v[b,x,y]
  let trace := c.evaluate BitOp.eval (fun i => input.toArray[i.val]?.getD false)
  return c.computedGates.length == 7 &&
    List.ofFn (trace ∘ c.output) == (if b then [y,x] else [x,y])

#guard [true,false].all fun b => [true,false].all fun x => [true,false].all fun y => check b x y
end Circuit

namespace Protocol
open Rounds

inductive Ask : Inputs where
  | reply : Ask "prover" Unit

-- The shared suffix consumes both named wires exactly once.
def body : Interaction Ask "prover" "verifier" (Fin 3) Unit :=
  let reply : Interaction Ask "prover" "verifier" Output Unit :=
    .letOp (.action (n := 2) (.reply 1 .reply fun _ xs =>
      some [xs 0 == [true] && xs 1 == [false]]))
      #v[Output.useful, Output.response].get (.ret Sum.inr)
  reply.comp choosePair

def give : Provider Ask Id := fun {_ _} q => match q with | .reply => some ()

def check (b x y : Bool) : Bool := Id.run do
  let a := normalize body
  let .ok g := a.graph | return false
  let input := #v[[b],[x],[y]]
  let expected := some [if b then x && !y else y && !x]
  let direct := runFlow (m := Id) body Move.action give (fun _ _ => ()) (some ∘ input.get)
  let fixed := runFlow (m := Id) g id give (fun _ _ => ()) (some ∘ input.get)
  return a.slots.length == 1 && direct () == expected && fixed () == expected

#guard [true,false].all fun b => [true,false].all fun x => [true,false].all fun y => check b x y
end Protocol
end Named
end Rounds.Examples.Flow

namespace Rounds.Examples.Placement
open Verity Verity.Dataflow
inductive Site | worker | service deriving DecidableEq
open Site

inductive Op : Type → Type → Type where
  | commit : Op Unit Unit
  | issue : Op (Unit ⊕ Unit) Unit
  | respond : Op (Unit ⊕ Unit) Unit

-- The worker has x and the service has r. The service can adapt its answer
-- to the request. Even a constant challenge must wait for the commitment.
def exchange : Dataflow (Placed Site Op) (Unit ⊕ Unit) Unit :=
  let request := (place worker (.atom Op.commit)).rewire (@Sum.inl Unit Unit)
  let issue := (place service (.atom Op.issue)).rewire
    (Sum.elim (fun _ => .inl (.inr ())) Sum.inr)
  (request.withInput ≫ issue).withInput ≫
    (place worker (.atom Op.respond)).rewire (Sum.elim (fun _ => .inl (.inl ())) Sum.inr)

variable {V : Type}

def eval (commit : V → V) (issue respond : V → V → V) :
    ∀ {I O}, Op I O → (I → V) → O → V
  | _, _, .commit, x, _ => commit (x ())
  | _, _, .issue, x, _ => issue (x (.inl ())) (x (.inr ()))
  | _, _, .respond, x, _ => respond (x (.inl ())) (x (.inr ()))

def source : Unit ⊕ Unit → Site := Sum.elim (fun _ => worker) (fun _ => service)

def trial (commit : V → V) (issue respond : V → V → V) (x r : V) :
    List (Site × V) × Option V :=
  let (messages, result) := exchange.runPair worker service source (fun _ => service)
    (eval commit issue respond) (fun _ => false) (Sum.elim (fun _ => x) (fun _ => r))
  (messages, result.map fun z => z.2 ⟨(), rfl⟩)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1000000 in
theorem deliveries (commit : V → V) (issue respond : V → V → V) (x r : V) :
    trial commit issue respond x r =
      let c := commit x
      let s := issue r c
      let t := respond x s
      ([(worker,c), (service,s), (worker,t)], some t) := by
  with_unfolding_all rfl

-- Replacing the worker cannot turn an adaptive input into an initial input.
-- The service must first receive one value from the worker.
theorem waits (commit : V → V) (issue respond : V → V → V) (r : V) :
    (project? source (fun _ => service) exchange).map (fun net =>
      (net service).run (Endpoint.handle (eval commit issue respond)) (fun _ => false) (fun _ => r)) =
      some (.recv worker fun c => .send worker (issue r c) (.recv worker fun t => .done fun _ => t)) := by
  with_unfolding_all rfl

inductive Guess : Type → Type → Type where
  | answer (b : Bool) : Guess Empty Unit

def answer (b : Bool) : Dataflow (Placed Site Guess) Unit Unit :=
  (place worker (atom (.answer b))).rewire Empty.elim

def guessing := Dataflow.branch () (answer true) (answer false)

theorem private_choice_rejected :
    project? (fun _ => service) (fun _ => service) guessing = none := by
  with_unfolding_all rfl

-- If disclosure is intentional, move the guard to its consumer before branching.
def disclosed := place worker (.ret id : Dataflow Guess Unit Unit) ≫ guessing

theorem explicit_choice_accepted :
    (project? (fun _ => service) (fun _ => service) disclosed).isSome = true := by
  with_unfolding_all rfl

end Rounds.Examples.Placement
