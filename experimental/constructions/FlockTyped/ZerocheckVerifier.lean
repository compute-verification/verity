module

public import constructions.FlockTyped.ZerocheckProgram

/-! The verifier's two outputs for arbitrary responses. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Circuit Arithmetic Linear
open Shape (axis prod batch)

/-- Both sumcheck verifiers fold a scalar claim against the issued challenges.
Only their local update and the fields attached to a coordinate differ. -/
theorem moveRounds_eq {E X : Type} [Zero E] [Add E] [Mul E] {D : Shape}
    (step : Circuit (Scalar.sum D) Pair) (move : X → E → E × E → E → E)
    (fields : E × E → X → E → D.Pos → E)
    (law : ∀ q x r s, run step (Sum.elim (scalar s) (fields q x r)) = pair (move x s q r) r)
    {n : Nat} (s : E) (x : Fin n → X) (r : Fin n → E) (q : Fin n → E × E) :
    run (.scan n step) (Sum.elim (scalar s) fun (i,j) => fields (q i) (x i) (r i) j) ∘ Sum.inl =
      scalar (moveRounds move x s q r) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    let first := run step (Sum.elim (scalar s) (fields (q 0) (x 0) (r 0)))
    let tail : (batch n Scalar D).Pos → E :=
      Sum.elim (first ∘ Sum.inl) fun (i,j) => fields (q i.succ) (x i.succ) (r i.succ) j
    change run (.scan n step) tail ∘ Sum.inl = _
    unfold tail first
    erw [law]
    rw [moveRounds_succ]
    exact ih (move (x 0) s (q 0) (r 0)) (fun i => x i.succ) (fun i => r i.succ)
      (fun i => q i.succ)

namespace Zerocheck
variable {E : Type} [Zero E] [Add E] [Mul E]

theorem pointwise_eq {k : Nat} (p : Circuit Pair Scalar) (a b : Fin k → E) :
    run (pointwise p k) (Sum.elim a b) = fun i => run p (pair (a i) (b i)) 0 := by
  funext i
  simp only [pointwise,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index only [Function.comp_apply,Wiring.get_ofFn,Wiring.get_right,
    Wiring.get_id,Sum.elim_inr]
  erw [Program.run_map]
  congr 1
  funext j
  cases j <;> simp [pair,scalar]

theorem addRows_eq (a b : Fin 64 → E) :
    run (pointwise add 64) (Sum.elim a b) = fun i => a i + b i := by
  erw [pointwise_eq add a b]
  funext i
  exact runAdd (pair (a i) (b i)) 0

theorem row_eq (a v : Fin 64 → E) :
    run (product 64) (Sum.elim a v) = scalar (rowDot v a) := by
  have h := readRow a (fun i => if hi : i < 64 then v ⟨i,hi⟩ else 0)
  simp only [Fin.isLt, dite_true, Fin.eta] at h
  exact h

theorem start_eq (a b v w : Fin 64 → E) :
    run start (Sum.elim (Sum.elim a b) (Sum.elim v w)) =
      pair (skipRound rowDot v w a b) (rowDot w b) := by
  simp only [start,wires,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]
  erw [addRows_eq, row_eq, row_eq]
  funext j
  cases j <;> simp -index [runAdd,pair,scalar,skipRound]

variable [OfNat E 1] [Inv E]

theorem step_eq (q : E × E) (x r s : E) :
    run step (Sum.elim (scalar s) (coordinate q x r)) = pair (zerocheckRound x s q r) r := by
  funext i
  cases i <;> simp only [step,coordinate,draw,zerocheckRound,pair,wires,run,Program.run_let,
    Program.run_ret,Program.feed] <;> simp -index [← run.eq_def,runAdd,runMul,scalar]

/-- Both numbers used downstream, for any skip domain, challenges and replies.
The first is compared with a·b. The second enters the ring switch. -/
theorem claims_eq (skip : SkipDomain E) (pinned : Fin 7 → E) (S : Constraints)
    (m : ZerocheckResponse E S) (ch : ZerocheckCoins E S) :
    let (ev,p) := checkZerocheck skip pinned S m ch
    run (claims (S.m - 6)) (inputs skip pinned S m ch) = pair p.claim ev.c := by
  simp only [claims,inputs,run,Program.run_let,Program.run_ret,Program.feed]
  simp -index only [← run.eq_def,Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,
    Wiring.get_id_eq,Function.comp_id,assoc,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr]
  erw [start_eq]
  simp only [pair,Sum.elim_comp_inl,Sum.elim_comp_inr]
  have h := moveRounds_eq step zerocheckRound coordinate step_eq
    (skipRound rowDot (skip.vanishing ch.z) (skip.other ch.z) m.rowAB m.rowC)
    (outerPoint pinned ch.outer) ch.ρ m.rounds
  unfold scan
  erw [h]
  rfl

end Zerocheck
end Constructions.FlockTyped
