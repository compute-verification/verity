import security.Proofs.Training.Exclusion
import security.Proofs.Examples.Port

/- A transmitting device sees all labels and may perform unlimited work.
   The receiver has all its gate values, no extra inputs and no prior state. -/
set_option autoImplicit false
namespace Verity.Example.Port
open Learning Matrix Party

/-- Without the matrix transcript constraint, this exact link suffices.
    The sender can compute and transmit the optimal predictor. -/
theorem unrestricted (w : Learning.Data 256) :
    learned w (predict (trace (weights w) ∘ circuit.output)) := by
  have eq : trace (weights w) ∘ circuit.output = weights w :=
    funext (receive (weights w))
  exact (congrArg (fun z : Bits 256 => learned w (predict z)) eq).mpr (exact_fit w)

/-- Over 2^512 equally likely labelings, no more than a 2^(-64) share
    can get both a verified period and better than 75% accuracy.
    The sender may use any encoding, even a many-to-one map. -/
theorem constrained (encode : Learning.Data 256 → Bits 256)
    (model : ({g // placed.block receivers window g} → Bool) → Bits 256 → Bool)
    (child : Child) (reg : Registration)
    (t : Learning.Data 256 → (system child).order.Tape Obs)
    (m : Learning.Data 256 → (system child).order.Messages)
    (net : ∀ w, (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),())) (t w)
      ((system child).order.visible (attester 1) (m w)))
    (input : ∀ w, (Period.messages (t w)).network = Link.expected (encode w)) :
    2^64 * hits (worlds 256) (fun w =>
      (system child).verify (reg,()) ((system child).order.visible verifier (m w)) = true ∧
      learned w (model (circuit.values (placed.block receivers window) (trace (encode w))))) ≤
        (worlds 256).length := by
  let E := fun w => (system child).verify (reg,())
    ((system child).order.visible verifier (m w)) = true
  have cap := Matrix.period_bound (t := 1) (s := 0) placed receivers window identityBit
    (fun w g => encode w (index g)) (fun _ => transfer) child _ (fixed_registration E reg)
    (fun w _ => t w) (fun w _ => m w) (fun w _ _ => net w) (fun _ h _ => h)
    (fun _ _ => fits) mediated (fun w _ i => by
      rw [input w,Subsingleton.elim i (0 : Fin 1)]
      exact (observed (encode w)).1)
    rfl (fun _ _ => legal) (fun _ _ => transfer.resident_bound fits .receiver 0)
    (fun _ => (Fin.elim0 : Bits 0)) (fun _ _ _ _ _ _ =>
      ⟨rfl,fun _ _ _ => rfl,fun g h => (no_local_input g h).elim⟩)
  have small := information cap model
  apply Nat.le_trans (Nat.mul_le_mul_left (2^64) small)
  rw [population]
  decide

end Verity.Example.Port
