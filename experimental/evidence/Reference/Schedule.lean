module

public import evidence.Reference.Round
public import verity.protocols.Composition
public import verity.protocols.proof.SPOT

/-! The partial numbering used by the fixed-schedule comparison theorems. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {I : Inputs} {X Y : Type} {n : Nat} {Op : Nat → Type u} {W : Nat → Type → Type}

def Local.number (a : Local I n) (deps : List Nat) : Round I :=
  match a with
  | .atParty p input f => ⟨p,deps,input,f,false⟩

def Local.wire (a : Local I n) (args : Fin n → Nat) : Round I :=
  a.number (List.ofFn args)

def reply (p : Party) (request : I p X) (fromId : Nat)
    (f : X → Message → Option Message) : Round I :=
  (Local.read p request f).wire fun _ => fromId

/-- Number the actions in execution order. A binding extends its parent
    scope by the child's results, which can alias earlier messages. -/
def scheduleWires {X Y : Type} (p : Dataflow.Program (Instruction Op W) Empty X Y)
    (wire : ∀ {k}, Op k → (Fin k → Nat) → Round I)
    (next : Nat) (inputs : X → Nat) : Option (RoundList I × (Y → Nat)) :=
  match p with
  | .ret refs => some ([], inputs ∘ refs)
  | .prim (.action op) => some ([wire op inputs], fun _ => next)
  | .let child args rest => do
    let (before, mid) ← scheduleWires child wire next (inputs ∘ args)
    let (after, outputs) ← scheduleWires rest wire (next + before.length) (Sum.elim inputs mid)
    return (before ++ after, outputs)
  | .prim (.compute _) | .branch .. | .scan .. => none
  | .annotate e _ => nomatch e

/-- A flat fragment starts with a bounded assignment of parent addresses.
    Choices, pure operations and unexpanded scans have no fixed round here. -/
def scheduleFlat (p : Dataflow.Program (Instruction Op W) Empty X Y)
    (wire : ∀ {k}, Op k → (Fin k → Nat) → Round I)
    (next : Nat) (inputs : X → Fin next) : Option (RoundList I × (Y → Nat)) :=
  scheduleWires p wire next (Fin.val ∘ inputs)

def schedule (p : Dataflow.Program (Instruction Op W) Empty X Y) (action : ∀ {k}, Op k → Local I k)
    (next : Nat) (inputs : X → Fin next) : Option (RoundList I × (Y → Nat)) :=
  scheduleFlat p (fun op => (action op).wire) next inputs

/-- The three rounds before any base proofs in a fixed schedule.
    The declaration already occupies position zero. -/
def spotPrefix (p v : Party) (witness : I p X) (first second : I v Message × Nat)
    (commit : X → Message → Option Message) : RoundList I :=
  let stages := spotStages (Op := fun n => (Fin n → Nat) → Round I)
    (fun ids => challenge v (List.ofFn ids) first)
    (fun ids => reply p witness (ids 1) commit)
    (fun ids => challenge v (List.ofFn ids) second)
  (scheduleFlat stages (fun op => op) 1 id).get (by rfl) |>.1

namespace RoundList

def unmark (g : RoundList I) : RoundList I :=
  g.map fun r => {r with output := false}

/-- Insert n earlier rounds, keeping the shared parent inputs in place. -/
def under (g : RoundList I) (n : Nat) (shared := 0) : RoundList I :=
  g.map (·.reindex (fun i => if i < shared then i else i + n))

/-- Run two protocols in order. Both retain their outputs. Only the
    shared parent inputs are available to both through dependencies. -/
def followedBy (a b : RoundList I) (shared := 0) : Except String (RoundList I) := do
  unless a.valid shared && b.valid shared do throw "invalid period"
  return a ++ b.under a.length shared

end RoundList

/-- Number a graph for fixed-transcript proofs. A parent input
    cannot serve as a new verdict. -/
def lower (g : Protocol (Local I) (Fin n) Unit) : Except String (RoundList I) := do
  let some (rounds, out) := schedule g (fun op => op) n id
    | throw "unresolved branch"
  let i := out ()
  unless n ≤ i do throw "output refers to a parent input"
  return rounds.zipIdx.map fun (r,j) => {r with output := n+j == i}

-- The only place a previously scheduled proof supplies numeric addresses.
def readRounds {k : Nat} (out : Nat) : RoundList I → Option (Protocol (Local I) (Fin k) Unit)
  | [] => if h : out < k then some (.ret fun _ => ⟨out,h⟩) else none
  | r :: rs => do
    let some args := r.dependencies.mapM (fun i =>
      if h : i < k then some (⟨i,h⟩ : Fin k) else none) | none
    return .step (.atParty r.party r.privateInput r.function) args.toArray.toVector
      (← readRounds (k := k+1) out rs)

/-- Import a scheduled argument, including the output of recursion. -/
def Protocol.ofRounds (inputs : Nat) (g : RoundList I) : Except String (Protocol (Local I) (Fin inputs) Unit) := do
  let [i] := g.outputs | throw "expected one result"
  let some body := readRounds (k := inputs) (inputs+i) g | throw "invalid dependency"
  return body

end Rounds
