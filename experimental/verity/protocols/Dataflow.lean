import verity.Dataflow
import verity.protocols.Round

set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {Op : Nat → Type u} {I : Inputs} {X Y : Type} {n : Nat}

/-- A round before wiring. The local computation cannot inspect the
    addresses chosen by its parent. -/
structure Action (I : Inputs) (n : Nat) where
  party : Party
  {α : Type}
  privateInput : PrivateInput I party α
  function : α → (Fin n → Message) → Option Message

def Action.wire (a : Action I n) (args : Fin n → Nat) : Round I :=
  ⟨a.party, List.ofFn args, a.privateInput, fun x xs =>
    if h : xs.length = n then a.function x fun i => xs[i.val]'(by omega)
    else none, false⟩

/-- A reply to one earlier message. -/
def reply (p : Party) (request : I p X) (fromId : Nat)
    (f : X → Message → Option Message) : Round I :=
  let a : Action I 1 := ⟨p, .ask request, fun x xs => f x (xs 0)⟩
  a.wire fun _ => fromId

/-- Preserve the order of the two arguments even when both refer to
    the same message. -/
def reply₂ (p : Party) (request : I p X) (first second : Nat)
    (f : X → Message → Message → Option Message) : Round I :=
  let a : Action I 2 := ⟨p, .ask request, fun x xs => f x (xs 0) (xs 1)⟩
  a.wire fun i => if i.val == 0 then first else second

/-- Emit a straight-line fragment. next is the first new message index.
    Results preserve order and aliases, even when a child returns one of
    its inputs. A dynamic choice needs a decision during execution. -/
def schedule {X Y : Type} (p : Dataflow Op X Y) (action : ∀ {k}, Op k → Action I k)
    (next : Nat) (inputs : X → Fin next) : Option (Protocol I × (Y → Nat)) :=
  match p with
  | .ret refs => some ([], Fin.val ∘ inputs ∘ refs)
  | .apply op args rest => do
    let scope := Sum.elim (Fin.castSucc ∘ inputs) (fun _ : Unit => Fin.last next)
    let (g, outputs) ← schedule rest action (next+1) scope
    return ((action op).wire (Fin.val ∘ inputs ∘ args) :: g, outputs)
  | .cond .. => none

end Rounds
