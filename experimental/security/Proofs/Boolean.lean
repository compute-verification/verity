import security.Definitions.Boolean
import security.Proofs.Unroll

set_option autoImplicit false
namespace Verity.Program.Boolean
open History
variable {n m j : Nat} {f : Boolean} {x : List Bool} {t : History BitOp j}

private theorem unroll_valid (p : Program BitOp n) (wire : Fin n → Fin m)
    (h : History BitOp m) (v : h.Valid BitOp.eval) (cost : h.sent.length ≤ h.operations)
    (ok : unroll p wire h x = some ⟨j,t⟩) :
    t.Valid BitOp.eval ∧ t.sent.length ≤ t.operations := by
  induction p generalizing m x with
  | halt =>
    cases x <;> simp [unroll] at ok
    cases ok.1
    cases eq_of_heq ok.2
    exact ⟨v,cost⟩
  | receive s _ ih =>
    cases x <;> cases s <;> simp only [unroll] at ok <;> try contradiction
    refine ih _ _ ?_ ?_ ok
    · exact h.take _ v _ _
    · simpa only [sent,operations] using cost
  | compute op args _ ih =>
    rw [unroll] at ok
    refine ih _ _ ?_ ?_ ok
    · exact h.calculate _ v _ _
    · simp only [sent,operations]
      exact Nat.le.step cost
  | branch i _ _ left right =>
    have next := h.calculate BitOp.eval v .copy (fun _ => wire i)
    rw [unroll] at ok
    split at ok
    · exact left _ _ next (Nat.le.step cost) ok
    · exact right _ _ next (Nat.le.step cost) ok
  | send i _ ih =>
    rw [unroll] at ok
    refine ih _ _ ?_ ?_ ok
    · exact transmit _ _ (h.calculate BitOp.eval v .copy (fun _ => wire i)) _
    simpa [sent,operations] using cost

theorem valid (ok : f.run x = some ⟨j,t⟩) :
    t.Valid BitOp.eval ∧ t.sent.length ≤ t.operations :=
  unroll_valid f id (.start fun i => (.publicInput, i == 1)) (fun _ => trivial)
    (Nat.le_refl 0) ok

theorem circuit (ok : f.run x = some ⟨j,t⟩) :
    t.trace = List.ofFn (t.circuit.evaluate BitOp.eval t.inputs) ∧
    t.sent = List.ofFn (t.circuit.evaluate BitOp.eval t.inputs ∘ t.circuit.output) ∧
    t.operations = t.circuit.computedGates.length :=
  ⟨congrArg List.ofFn (t.evaluates _ (valid ok).1).symm,
    (t.execution _ (valid ok).1).symm, t.count.symm⟩

end Verity.Program.Boolean
