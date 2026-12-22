import verity.protocols.Dataflow
import verity.protocols.proof.Recursion

/- Normalize a two-party public transcript for recursion. Every transmitted
   message is shared by both parties. A computation on those messages is
   reproducible by both parties and introduces no new message. -/
set_option autoImplicit false
namespace Rounds
open Verity
variable {I : Inputs} {p v : Party} {n : Nat}

/-- Interpret the operations of an ordinary dataflow graph at the
    two-party boundary. Widths are in bits. -/
inductive Move (I : Inputs) (p v : Party) (n : Nat) where
  | reply {α : Type} (width : Nat) (request : I p α)
      (f : α → (Fin n → Message) → Option Message)
  | challenge (slot : I v Message × Nat)
  | compute (f : (Fin n → Message) → Message)

private def sized (width : Nat) (m : Message) : Option Message :=
  if m.length = width then some m else none

/-- Ordinary selected-arm execution, before reserving any messages. -/
def Move.action : Move I p v n → Action I n
  | .reply w req f => ⟨p,.ask req,fun x args => (f x args).bind (sized w)⟩
  | .challenge (req,w) => ⟨v,.ask req,fun r _ => sized w r⟩
  | .compute f => ⟨v,.none,fun _ args => some (f args)⟩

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
      | some a => (f a xs).bind (sized w)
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

private structure Fragment (I : Inputs) (p v : Party) (Y : Type) where
  slots : List (Slot I p v)
  valid : List Message → Bool
  out : Y → Wire

/-- Every new wire is either an earlier transcript position or a pure
    computation on earlier wires. Only actual messages occupy slots. -/
private def lower {X Y : Type} (g : Dataflow (Move I p v) X Y)
    (inputs : X → Wire) (next : Nat) (active : List Message → Bool) : Fragment I p v Y :=
  match g with
  | .ret refs => ⟨[],fun _ => true,inputs ∘ refs⟩
  | .apply op args rest =>
    let arguments := fun xs i => inputs (args i) xs
    let send := fun (slot : Slot I p v) =>
      let scope := Sum.elim inputs (fun _ : Unit => fun xs => xs[next]?.getD [])
      let tail := lower rest scope (next+1) active
      {tail with slots := slot :: tail.slots}
    match op with
    | .challenge slot => send (.challenge slot)
    | .reply w req f => send (.reply w req active fun x xs => f x (arguments xs))
    | .compute f => lower rest (Sum.elim inputs (fun _ => f ∘ arguments)) next active
  | .cond b yes no rest =>
    let enabled := fun bit xs => active xs && inputs b xs == [bit]
    let t := lower yes inputs next (enabled true)
    let f := lower no inputs (next + t.slots.length) (enabled false)
    let result := fun i xs => if inputs b xs == [true] then t.out i xs else f.out i xs
    let tail := lower rest (Sum.elim inputs result) (next + t.slots.length + f.slots.length) active
    let valid := fun xs => (!active xs || (inputs b xs).length == 1) &&
      t.valid xs && f.valid xs && tail.valid xs
    ⟨t.slots ++ f.slots ++ tail.slots,valid,tail.out⟩

end Normalize

open Normalize in
/-- Reserve slots in source order. Both arms start with the same earlier
    wires. Only the selected outputs enter the shared continuation. -/
def normalize (graph : Dataflow (Move I p v) (Fin n) Unit) : Normalized I p v n :=
  let a := lower graph (fun i xs => xs[i.val]?.getD []) n (fun _ => true)
  ⟨a.slots, fun xs => a.valid xs && a.out () xs == [true]⟩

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
