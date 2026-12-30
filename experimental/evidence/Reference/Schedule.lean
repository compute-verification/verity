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

def Protocol.Op.number (a : Protocol.Op I .any n) (deps : List Nat) : Round I :=
  match a with
  | .atParty p input f => ⟨p,deps,input,f,false⟩

def Protocol.Op.wire (a : Protocol.Op I .any n) (args : Fin n → Nat) : Round I :=
  a.number (List.ofFn args)

def reply (p : Party) (request : I p X) (fromId : Nat)
    (f : X → Message → Option Message) : Round I :=
  (Protocol.Op.read p request f).wire fun _ => fromId

/-- Emit a straight-line fragment. next is the first new message index.
    Results preserve order and aliases, even when a child returns one of
    its inputs. Choices and local bindings are outside this model. -/
def scheduleFlat {X Y : Type} (p : Dataflow (Instruction Op W) X Y) (wire : ∀ {k}, Op k → (Fin k → Nat) → Round I)
    (next : Nat) (inputs : X → Fin next) : Option (RoundList I × (Y → Nat)) :=
  match p with
  | .ret refs => some ([], Fin.val ∘ inputs ∘ refs)
  | .letOp (.action op) args rest => do
    let scope := Sum.elim (Fin.castSucc ∘ inputs) (fun _ : Unit => Fin.last next)
    let (g, outputs) ← scheduleFlat rest wire (next+1) scope
    return (wire op (Fin.val ∘ inputs ∘ args) :: g, outputs)
  | .letOp (.compute _) _ _ | .cond .. | .loop .. => none

def schedule (p : Dataflow (Instruction Op W) X Y) (action : ∀ {k}, Op k → Protocol.Op I .any k)
    (next : Nat) (inputs : X → Fin next) : Option (RoundList I × (Y → Nat)) :=
  scheduleFlat p.unrollLoops (fun op => (action op).wire) next inputs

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
def lower (g : Protocol I (Fin n) Unit) : Except String (RoundList I) := do
  let some (rounds, out) := schedule g (fun op => op) n id
    | throw "unresolved branch"
  let i := out ()
  unless n ≤ i do throw "output refers to a parent input"
  return rounds.zipIdx.map fun (r,j) => {r with output := n+j == i}

-- The only place a previously scheduled proof supplies numeric addresses.
def readRounds {k : Nat} (out : Nat) : RoundList I → Option (Protocol I (Fin k) Unit)
  | [] => if h : out < k then some (.ret fun _ => ⟨out,h⟩) else none
  | r :: rs => do
    let some args := r.dependencies.mapM (fun i =>
      if h : i < k then some (⟨i,h⟩ : Fin k) else none) | none
    return .step (.atParty r.party r.privateInput r.function) args.toArray.toVector
      (← readRounds (k := k+1) out rs)

/-- Import a scheduled argument, including the output of recursion. -/
def Protocol.ofRounds (inputs : Nat) (g : RoundList I) : Except String (Protocol I (Fin inputs) Unit) := do
  let [i] := g.outputs | throw "expected one result"
  let some body := readRounds (k := inputs) (inputs+i) g | throw "invalid dependency"
  return body

end Rounds
