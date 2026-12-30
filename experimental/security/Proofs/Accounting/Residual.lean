module

public import security.Proofs.Accounting.Compute.Block

@[expose] public section

/- One gate contributes at most one bit. Describe an arbitrary observation
   once, then include only the operations it fails to determine. No gate
   of the declared circuit needs a counterpart on the physical circuit. -/
set_option autoImplicit false
namespace Verity.Accounting
open Security
variable {Op : Nat → Type} (C : CircuitDescription Op) {W K : Type}
  (S : C.Gate → Prop) (τ : W → C.Trace) (seen : W → K)

open Classical in
/-- Use all runs of the candidate, even those with verdict zero.
    A Boolean operation occurs once however often its value is used. -/
noncomputable def residual :=
  (List.finRange C.size).filter fun g =>
    decide (S g ∧ ¬seen ⟶[∞,0] (fun w => τ w g))

theorem residual_bound {E : W → Prop} {n : Nat}
    (cap : possibilities E seen (2^n)) :
    possibilities E (fun w => C.values S (τ w)) (2^(n + (residual C S τ seen).length)) := by
  classical
  rw [Nat.pow_add]
  let rest := residual C S τ seen
  apply (cap.pair (bits E (fun w => τ w ∘ rest.get))).determines
  intro u v _ _ eq
  obtain ⟨same,free⟩ := Prod.mk.inj eq
  funext g
  by_cases h : seen ⟶[∞,0] (fun w => τ w g.val)
  · exact h same
  · have mem : g.val ∈ rest := by simp [rest,residual,g.property,h]
    obtain ⟨i,hi⟩ := List.mem_iff_get.mp mem
    change τ u g.val = τ v g.val
    rw [← hi]
    exact congrFun free i

/-- The bound remains valid when the set of determined gates is empty. -/
theorem all_values (E : W → Prop) :
    possibilities E (fun w => C.values S (τ w)) (2^(C.work S (fun _ => 1))) := by
  classical
  let ops := (List.finRange C.size).filter fun g => decide (S g)
  have count : C.work S (fun _ => 1) = ops.length := by
    simpa [ops] using units C S (fun _ => true)
  rw [count]
  apply (bits E (fun w => τ w ∘ ops.get)).determines
  intro u v _ _ eq
  funext g
  have mem : g.val ∈ ops := by simp [ops,g.property]
  obtain ⟨i,hi⟩ := List.mem_iff_get.mp mem
  change τ u g.val = τ v g.val
  rw [← hi]
  exact congrFun eq i

end Verity.Accounting
