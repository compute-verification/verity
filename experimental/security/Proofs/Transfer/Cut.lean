module

public import security.Proofs.Complexity
public import verity.circuits.Program

/-! Replacing named gates preserves every wire on the event where
the supplied values are correct. The replacement gets no success bit. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Verity.Program Verity.CircuitDescription
variable {W I O : Type} (C : CircuitDescription BitOp)

abbrev cut (keep : C.Gate → Bool) : CircuitDescription BitOp where
  size := C.size
  gate g := if keep g then C.gate g else .input
  outputCount := C.outputCount
  output := C.output

theorem cut_gates (keep : C.Gate → Bool) :
    (cut C keep).computedGates = C.computedGates.filter keep := by
  unfold computedGates
  rw [List.filter_filter]
  apply List.filter_congr
  intro g _
  change C.Gate at g
  cases e : C.gate g <;> cases h : keep g <;> simp [computed,h,e]

theorem cut_eval (keep : C.Gate → Bool) (τ : C.Trace)
    (valid : ∀ g, C.correctAt BitOp.eval τ g) (supply : C.Trace)
    (same : ∀ g, (cut C keep).computed g = false → supply g = τ g) :
    (cut C keep).evaluate BitOp.eval supply = τ := by
  refine evaluate_eq _ _ _ _ ?_ same
  intro g
  change C.Gate at g
  cases h : keep g
  · simp [correctAt,h]
  · cases e : C.gate g with
    | input => simp [correctAt,h,e]
    | apply _ _ => simpa only [correctAt,cut,h,ite_true,e] using valid g

theorem substitute [Nonempty I] (E : W → Prop) (X : W → I → Bool)
    (tr : W → C.Trace) (valid : ∀ w g, C.correctAt BitOp.eval (tr w) g)
    (keep : C.Gate → Bool)
    (give : ∀ g, (C.computed g = false ∨ keep g = false) →
      ∃ i, ∀ w, E w → tr w g = X w i)
    (read : O → C.Gate) :
    X ⟶[BitOp.eval,E,(C.computedGates.filter keep).length] (fun w => tr w ∘ read) := by
  classical
  have found (g : C.Gate) (h : (cut C keep).computed g = false) :
      ∃ i, ∀ w, E w → tr w g = X w i := by
    have ok : C.computed g = false ∨ keep g = false := by
      cases e : C.gate g <;> cases p : keep g <;> simp [computed,e,p] at h ⊢
    exact give g ok
  let feed (g : C.Gate) := if h : (cut C keep).computed g = false then
    (found g h).choose else Classical.ofNonempty
  refine ⟨cut C keep,by rw [cut_gates]; exact Nat.le_refl _,feed,read,?_⟩
  intro w hw
  have eq : (cut C keep).evaluate BitOp.eval (X w ∘ feed) = tr w := by
    apply cut_eval C keep (tr w) (valid w)
    intro g h
    change X w (feed g) = tr w g
    dsimp only [feed]
    rw [dite_eq_left h]
    exact ((found g h).choose_spec w hw).symm
  rw [eq]

end Verity.Transfer
