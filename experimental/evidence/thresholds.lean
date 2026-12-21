import security.Proofs.Training.Weights
/- Two sufficient conditions under which an upper bound on Φ₃ admits
   the candidate for free, regardless of any protocol evidence. -/
set_option autoImplicit false
namespace Verity.Learning.MACs
variable {Op : Nat → Type} {W I : Type} {p q g b : Nat} {C : CircuitDescription Op}
  (m : MACs C) (eval : ∀ {n}, Op n → Bits n → Bool) (free : W → I → Bool)

/-- Reuse the entire learner if all its inputs are available. -/
theorem rerun (x : W → C.Trace)
    (raw : ∀ j, C.computed j = false → ∃ i, ∀ w, Sum.elim id (free w) i = x w j)
    (budget : C.computedGates.length ≤ g) (pos : 0 < p) (valid : p ≤ q) :
    m.phi3 eval free (fun w => C.evaluate eval (x w)) p q g b := by
  have source (j : C.Gate) : ∃ i, C.computed j = false →
      ∀ w, Sum.elim (Sum.elim id (free w)) (fun _ : Fin b => false) i = x w j := by
    cases op : C.computed j with
    | false =>
      obtain ⟨v|i,h⟩ := raw j op
      · exact ⟨.inl (.inl v),fun _ => h⟩
      · exact ⟨.inl (.inr i),fun _ => h⟩
    | true => exact ⟨.inl (.inl false),by simp⟩
  refine ⟨pos,valid,List.finRange _,List.nodup_finRange _,Nat.mul_le_mul_right _ valid,
    fun _ _ => false,C,budget,fun j => (source j).choose,fun i => m.weight i.1.val i.2,?_⟩
  intro w _
  have eq := C.evaluate_eq eval
    (fun j => Sum.elim (Sum.elim id (free w)) (fun _ : Fin b => false) (source j).choose)
    (C.evaluate eval (x w)) (C.evaluate_correct eval (x w))
    (fun j h => ((source j).choose_spec h w).trans (C.evaluate_input eval (x w) j h).symm)
  exact congrArg (fun z : C.Trace => fun i : m.Positions (List.finRange m.count) =>
    z (m.weight i.1.val i.2)) eq

/-- Send a fixed list of bits directly as advice. A shared gate only
    needs to appear once, even when all selected MACs read it. -/
theorem copy (τ : W → C.Trace) (A : List m.Use) (once : A.Nodup)
    (pos : 0 < p) (valid : p ≤ q) (enough : p*m.total ≤ q*m.mass A)
    (bits : List C.Gate) (budget : bits.length ≤ b)
    (present : ∀ i : m.Positions A, m.weight i.1.val i.2 ∈ bits) :
    m.phi3 eval free τ p q g b := by
  let wire : CircuitDescription Op := ⟨bits.length,fun _ => .input,0,Fin.elim0,.empty⟩
  let advice (w : W) (j : Fin b) := if h : j.val < bits.length then τ w (bits.get ⟨_,h⟩) else false
  have found := fun i => List.mem_iff_get.mp (present i)
  refine ⟨pos,valid,A,once,enough,advice,wire,?_,fun j => .inr (j.castLE budget),
    fun i => (found i).choose,fun w _ => ?_⟩
  · have empty : wire.computedGates = [] := List.filter_eq_nil_iff.mpr (fun _ _ => by simp [CircuitDescription.computed,wire])
    rw [empty]; exact Nat.zero_le _
  · funext i
    rw [Function.comp_apply,wire.evaluate_input eval _ _ rfl]
    change advice w _ = _
    simp [advice,(found i).choose.isLt]
    exact congrArg (τ w) (found i).choose_spec

#print axioms rerun
#print axioms copy
end Verity.Learning.MACs
