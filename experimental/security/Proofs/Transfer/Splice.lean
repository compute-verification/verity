import security.Definitions.Correspondence
import security.Proofs.Transfer.Cut
import security.Proofs.Transfer.Finite

/-! Fixed wires and gate removal for an ordered vector of functions.
The input distribution, choice of coordinates and protocol are external.
No salt or matrix operations occur in the statement. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J Y : Type} (C : CircuitDescription BitOp)
  (feed : C.Gate → I) (pin : J → C.Gate)

noncomputable def used : List C.Gate :=
  C.computedGates.filter fun g => decide (∃ j, pin j = g)

def trace (X : W → I → Bool) (w : W) := C.evaluate BitOp.eval (X w ∘ feed)

/-- Remove every distinct computed gate supplying a checked coordinate.
Only the remaining circuit sees the reconstructed vector as an input. -/
theorem splice [Nonempty I] (X : W → I → Bool) (T : W → J → Bool)
    (E : W → Prop) (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
    (read : Y → C.Gate) :
    let slack := C.computedGates.length - (used C pin).length
    ∃ D : CircuitDescription BitOp, D.computedGates.length ≤ slack ∧
      ∃ (f : D.Gate → I ⊕ J) (r : Y → D.Gate),
        ∀ w, E w → D.evaluate BitOp.eval (Sum.elim (X w) (T w) ∘ f) ∘ r =
          trace C feed X w ∘ read := by
  intro slack
  let keep := fun g => decide (¬ ∃ j, pin j = g)
  have give (g : C.Gate) (h : C.computed g = false ∨ keep g = false) :
      ∃ i : I ⊕ J, ∀ w, E w → trace C feed X w g = Sum.elim (X w) (T w) i := by
    rcases h with prim | gone
    · exact ⟨.inl (feed g),fun w _ => C.evaluate_input _ _ g prim⟩
    · have yes : ∃ j, pin j = g := by simpa [keep] using gone
      obtain ⟨j,rfl⟩ := yes
      exact ⟨.inr j,fun w hw => congrFun (ok w hw) j⟩
  have parts (gs : List C.Gate) :
      (gs.filter keep).length + (gs.filter fun g => decide (∃ j, pin j = g)).length =
        gs.length := by
    induction gs with
    | nil => rfl
    | cons g gs ih =>
      by_cases e : ∃ j, pin j = g <;>
        simp only [List.filter_cons,keep,e,not_true_eq_false,not_false_eq_true,decide_true,
          decide_false,Bool.false_eq_true,ite_true,ite_false,List.length_cons] at ih ⊢ <;> omega
  obtain ⟨D,sz,f,r,agree⟩ := substitute C E (fun w => Sum.elim (X w) (T w)) (trace C feed X)
    (fun _ => C.evaluate_correct _ _) keep give read
  have le : D.computedGates.length ≤ slack := by
    have eq := parts C.computedGates
    unfold slack used
    omega
  exact ⟨D,le,f,r,agree⟩

section
variable {X : W → I → Bool} {T : W → J → Bool}

/-- Choose the actual source of every coordinate once on the whole family. -/
theorem pins {C : CircuitDescription BitOp} {feed : C.Gate → I} {E : W → Prop}
    (match' : Matches E (trace C feed X) T (fun _ => True) (fun _ => True)) :
    ∃ pin : J → C.Gate, ∀ w, E w → trace C feed X w ∘ pin = T w := by
  exact ⟨fun j => (match' j trivial).choose,fun w hw =>
    funext fun j => (match' j trivial).choose_spec.2 w hw⟩

end
end Verity.Transfer
