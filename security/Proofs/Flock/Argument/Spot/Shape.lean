import Proofs.Flock.Argument.Spot.Delivery
import Proofs.Flock.Argument.Spot.Interaction
import verity.protocols.proof.SPOT

/-!
# The turns of Core's `spot` over Flock's session

`kinds`: a graph's turns in order, each a reply or a challenge; `kinds_movesWired`: those of one copy of Flock's session.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Verity.Flock.Argument

section Kinds

variable {I : Inputs} {p v : Party} {A B C : Type}

theorem kinds_rewire (g : Interaction I p v A B) (f : A → C) : kinds (g.rewire f) = kinds g := by
  simp [kinds, Dataflow.actions_rewire]

theorem kinds_comp (g : Interaction I p v A B) (k : Interaction I p v B C) :
    kinds (k.comp g) = kinds g ++ kinds k := by
  simp [kinds, Dataflow.actions_comp, List.filterMap_append]

theorem kinds_ret (refs : B → A) : kinds (.ret refs : Interaction I p v A B) = [] := rfl

theorem kinds_compute {n : Nat} (f : (Fin n → Message) → Message) (args : Fin n → A)
    (rest : Interaction I p v (A ⊕ Unit) B) : kinds (.letOp (.action (.compute f)) args rest) = kinds rest := rfl

theorem kinds_reply {n : Nat} {α : Type} (w : Nat) (req : I p α) (f : α → (Fin n → Message) → Option Message)
    (args : Fin n → A) (rest : Interaction I p v (A ⊕ Unit) B) :
    kinds (.letOp (.action (.reply w req f)) args rest) = none :: kinds rest := rfl

theorem kinds_challenge {n : Nat} (slot : I v Message × Nat) (args : Fin n → A)
    (rest : Interaction I p v (A ⊕ Unit) B) : kinds (.letOp (.action (.challenge slot)) args rest) = some slot :: kinds rest := rfl

theorem kinds_local {n : Nat} {K : Type} (f : WireFn n K) (args : Fin n → A)
    (rest : Interaction I p v (A ⊕ K) B) : kinds (.letOp (.compute f) args rest) = kinds rest := rfl

theorem kinds_cond {k : Nat} (b : A) (yes no : Interaction I p v A (Fin k)) (rest : Interaction I p v (A ⊕ Fin k) B) :
    kinds (.cond b yes no rest) = kinds yes ++ kinds no ++ kinds rest := by
  simp [kinds, Dataflow.actions_cond, List.filterMap_append]

theorem kinds_loop {S X Y : Type} {n : Nat} (body : Fin n → Interaction I p v (S ⊕ X) (S ⊕ Y))
    (args : Dataflow.Batch S n X → A) (rest : Interaction I p v (A ⊕ Dataflow.Batch S n Y) B) :
    kinds (.loop body args rest) = ((List.finRange n).flatMap fun i => kinds (body i)) ++ kinds rest := by
  simp only [kinds, Dataflow.actions_loop, List.filterMap_append]
  rw [kinds_flatMap]; rfl

end Kinds

/-- The turns of Flock's session from position `i`: a reply, or coins with their request and width. -/
def kindsOf : Nat → List Turn → List (Kind Ask "verifier")
  | _, [] => []
  | i, .reply :: ts => none :: kindsOf (i + 1) ts
  | i, .coins bits :: ts => some (.coins i, bits) :: kindsOf (i + 1) ts

theorem kinds_movesWired (widths : Nat → Nat) (check : List Message → Bool) :
    ∀ (turns : List Turn) (i : Nat) {S : Type} (w : Fin (1 + i) → S),
      kinds (movesWired widths check i w turns) = kindsOf i turns
  | [], i, S, w => by simp [movesWired, kinds_compute, kinds_ret, kindsOf]
  | .reply :: turns, i, S, w => by
    simp [movesWired, kinds_reply, kindsOf, kinds_movesWired widths check turns]
  | .coins bits :: turns, i, S, w => by
    simp [movesWired, kinds_challenge, kindsOf, kinds_movesWired widths check turns]

variable {X A R B : Type}

end FlockArgument.Spot
