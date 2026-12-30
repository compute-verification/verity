module

public import security.Proofs.Models.Training
public import security.Proofs.Training.Prediction

@[expose] public section

/- The task, population, available prior information, decoder and efficiency
   requirements are fixed before varying the hidden data. The caller fixes the physical budget
   and provides the predictor produced by the candidate circuit on each run. -/
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {W Model : Type} {d : Nat}

/-- A joint bound alone permits perfect training on runs with verdict zero.
    To exclude a *reliable* learner, also bound how often the verifier refuses. -/
theorem exclusion {runs : List W} {quality : W → Model → Prop} {produce : W → Model}
    {within : Prop} {required : Nat} (one : W → Prop) {joint refusals : Nat}
    (sound : within → hits runs (fun w => one w ∧ quality w (produce w)) ≤ joint)
    (reliable : hits runs (fun w => ¬one w) ≤ refusals)
    (gap : joint + refusals < required) :
    ¬prohibited runs quality required within produce := by
  classical
  rintro ⟨budget,often⟩
  have bound := Nat.le_trans (hits.split runs (a := fun w => quality w (produce w))
    (fun w ok => if h : one w then .inl ⟨h,ok⟩ else .inr h))
    (Nat.add_le_add (sound budget) reliable)
  exact Nat.not_le_of_gt gap (Nat.le_trans often bound)

/-- This bound also applies to tasks without unique answers. One fixed
    model is allowed to meet the target on up to L datasets. -/
theorem by_count {K : Type} {N L : Nat} {E : W → Prop} {record : W → K}
    (runs : List W) (quality : W → Model → Prop) (decode : K → Model)
    (cap : possibilities E record N)
    (ambiguity : ∀ m, hits runs (fun w => quality w m) ≤ L) :
    hits runs (fun w => E w ∧ quality w (decode (record w))) ≤ N * L := by
  obtain ⟨xs,len,mem⟩ := cap
  have bound := hits.union runs xs (fun k w => quality w (decode k)) (fun _ => L)
    (fun k _ => ambiguity (decode k))
  have total (l : List K) : (l.map (fun _ => L)).sum = l.length * L := by
    induction l with
    | nil => simp
    | cons _ _ ih => simp [ih,Nat.add_mul,Nat.add_comm]
  rw [total] at bound
  exact Nat.le_trans (hits.mono runs (fun w h => ⟨record w,mem w h.1,h.2⟩))
    (Nat.le_trans bound (Nat.mul_le_mul_right _ len))

/-- Same target family with a tunable maximum number of mistakes. -/
def target (allowed : Nat) (w : Data d) (f : Bits d → Bool) := mistakes w f ≤ allowed

theorem strict {allowed : Nat} {w : Data d} {f : Bits d → Bool}
    (margin : 4*allowed < 2^d) (ok : target allowed w f) : learned w f :=
  Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 4 ok) margin

theorem ambiguity (d : Nat) (f : Bits d → Bool) :
    hits (worlds d) (fun w => learned w f) ≤ 2^d := by
  apply (bits (fun w => learned w f) (side true)).count _ (unique d)
  exact fun _ _ a b eq => recover eq (identifies a b)

end Verity.Learning
