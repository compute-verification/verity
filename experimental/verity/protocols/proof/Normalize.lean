import verity.protocols.Dataflow
import verity.protocols.proof.Recursion

/- Normalize a two-party public transcript for recursion. Every transmitted
   message is shared by both parties. A computation on those messages is
   reproducible by both parties and introduces no new message. -/
set_option autoImplicit false
namespace Rounds
open Verity
variable {I : Inputs} {p v : Party} {n : Nat}

namespace Normalized

/-- The control predicate of each reply reads only its earlier transcript.
    Inactive challenges still consume fresh randomness. -/
inductive Slot (I : Inputs) (p v : Party) where
  | reply {α : Type} (width : Nat) (request : I p α) (active : List Message → Bool)
      (f : α → List Message → Option Message)
  | challenge (slot : I v Message × Nat)

def Slot.round (i : Nat) : Slot I p v → Round I
  | .challenge slot => Rounds.challenge v (List.range i) slot
  | .reply w req active f =>
    ⟨p,List.range i,.whenActive req active,fun x xs => match x with
      | some a => (f a xs).bind (Move.sized w)
      | none => some (List.replicate w false),false⟩

def Slot.canonical (xs : List Message) (msg : Message) : Slot I p v → Bool
  | .challenge (_,w) => msg.length == w
  | .reply w _ active _ =>
    msg.length == w && (active xs || msg == List.replicate w false)

def Slot.coins : Slot I p v → Option (I v Message × Nat)
  | .challenge slot => some slot
  | .reply .. => none

end Normalized

/-- Public statement inputs occupy the first n positions. -/
structure Normalized (I : Inputs) (p v : Party) (n : Nat) where
  slots : List (Normalized.Slot I p v)
  decide : List Message → Bool

namespace Normalized
variable (a : Normalized I p v n)

def canonical (xs : List Message) : Bool :=
  xs.length == n + a.slots.length && (a.slots.zipIdx n).all fun (s,i) =>
    xs[i]?.any (s.canonical (xs.take i))

def protocol : Protocol I :=
  (a.slots.zipIdx n).map (fun (s,i) => s.round i) ++
    [verdict v (List.range (n + a.slots.length)) (fun xs => a.canonical xs && a.decide xs)]

def challenges := a.slots.filterMap Slot.coins

end Normalized

namespace Normalize
open Normalized
-- The runtime requires every prefix position before dispatch. The
-- final check also requires exactly the public transcript length.
private abbrev Wire := List Message → Message

-- The same fold as the direct interpreter. Instead of running either
-- party, record the slots and build a checker over their transcript.
private structure Layout (I : Inputs) (p v : Party) where
  next : Nat
  slots : List (Slot I p v) := []
  valid : List Message → Bool := fun _ => true

-- Layout contains typed private requests, one universe above messages.
private def Build (I : Inputs) (p v : Party) (α : Type) :=
  (List Message → Bool) → Layout I p v → α × Layout I p v

private instance : Monad (Build I p v) where
  pure x _ a := (x,a)
  bind f g active a := let (x,b) := f active a; g x active b

private def perform (op : Move I p v n) (args : Fin n → Wire) : Build I p v Wire := fun active a =>
  let emit := fun slot =>
    ((fun xs : List Message => xs[a.next]?.getD []),
      {a with slots := slot :: a.slots, next := a.next + 1})
  match op with
  | .challenge slot => emit (.challenge slot)
  | .reply w req f => emit (.reply w req active fun x xs => f x fun i => args i xs)
  | .compute f => (fun xs => f fun i => args i xs, a)

private def choose (b : Wire) (yes no : Unit → Build I p v (Fin n → Wire)) :
    Build I p v (Fin n → Wire) := fun active a =>
  let valid := fun xs => a.valid xs && (!active xs || (b xs).length == 1)
  let arm := fun bit => fun xs => active xs && b xs == [bit]
  let (t,taken) := yes () (arm true) {a with valid}
  let (f,both) := no () (arm false) taken
  (fun i xs => if b xs == [true] then t i xs else f i xs, both)

end Normalize

open Normalize in
/-- Reserve slots in source order. Both arms start with the same earlier
    wires. Only the selected outputs enter the shared continuation. -/
def normalize (graph : Dataflow (Move I p v) (Fin n) Unit) : Normalized I p v n :=
  let build := graph.foldM (m := Build I p v) perform (fun _ => choose)
    (fun i xs => xs[i.val]?.getD [])
  let (out,a) := build (fun _ => true) {next := n}
  ⟨a.slots.reverse, fun xs => a.valid xs && out () xs == [true]⟩

end Rounds

namespace Rounds.Normalized
variable {I : Inputs} {p v : Party} {n : Nat}

private theorem issued (different : p ≠ v) (slots : List (Slot I p v)) (start : Nat) :
    let rs := ((slots.zipIdx start).map (fun (s,i) => s.round i)).filter (·.party == v)
    let cs := slots.filterMap Slot.coins
    rs.length = cs.length ∧
      rs = rs.zipWith (fun r c => challenge v r.dependencies c) cs := by
  induction slots generalizing start with
  | nil => exact ⟨rfl,rfl⟩
  | cons s slots ih =>
    have h := ih (start+1)
    cases s with
    | reply =>
      simpa [List.zipIdx_cons,List.filterMap_cons,Slot.round,Slot.coins,different] using h
    | challenge c =>
      simp only [List.zipIdx_cons,List.map_cons,List.filter_cons,List.filterMap_cons,Slot.coins,
        Slot.round,challenge,beq_self_eq_true,ite_true,List.length_cons,List.zipWith_cons_cons]
      exact ⟨congrArg Nat.succ h.1,congrArg (List.cons _) h.2⟩

/-- The verifier's challenge schedule follows from the source alone. -/
theorem verifierRounds (a : Normalized I p v n) (different : p ≠ v) :
    VerifierRounds a.protocol v a.challenges := by
  simp only [VerifierRounds,protocol,challenges,List.dropLast_concat]
  exact ⟨(issued different a.slots n).1,(issued different a.slots n).2,List.range (n + a.slots.length),fun xs => a.canonical xs && a.decide xs,by simp⟩

end Rounds.Normalized
