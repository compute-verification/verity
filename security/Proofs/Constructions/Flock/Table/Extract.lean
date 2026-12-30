module

public import Proofs.Flock.Soundness.Extract

/-!
# Extraction by filling, joint form

`joint_tight` bounds, for any game, the probability that a fresh run has `Acc` while the table filled from `K`
independent runs fails `Good`.
-/

@[expose] public section

namespace FlockSoundness.Extract

open Game Rewinding

variable {β P V : Type} [Fintype P] [DecidableEq V]

open Classical in
/-- If a run accepts with probability at most `εc` more than it leaves any filled table that fails `Good`, it accepts
while the table filled from `K` runs fails `Good` with probability at most `εc + K·Pr₂[conflict] + |P|/(e·K)`. -/
theorem joint_tight (g : Game β) (s : Strategy g) (op : β → P → Option V) (z₀ : P → V) (Acc : β → Prop)
    (Good : List β → Prop) (εc : ℝ) (hεc : 0 ≤ εc)
    (hGood : ∀ bs, ¬ Good bs →
      expect (ind Acc) g s ≤ εc + expect (ind fun ω => ∃ p, Off op (firstTable op z₀ bs) ω p) g s)
    (K : ℕ) (hK : 1 ≤ K) :
    expectN g s K (fun bs => expect (ind fun ω => Acc ω ∧ ¬ Good bs) g s) ≤
      εc + (K * expect₂ (fun a a' => ind (fun x : β × β => ∃ p, ConflictAt op x p) (a, a')) g s +
        Fintype.card P / (Real.exp 1 * K)) := by
  have hprod : (fun bs => expect (ind fun ω => Acc ω ∧ ¬ Good bs) g s) =
      fun bs => expect (ind Acc) g s * ind (fun bs => ¬ Good bs) bs := by
    funext bs
    by_cases hc : Good bs
    · have : (ind fun ω => Acc ω ∧ ¬ Good bs) = fun _ => 0 := by
        funext ω; simp [ind, hc]
      rw [this, expect_const]
      simp [ind, hc]
    · have : (ind fun ω => Acc ω ∧ ¬ Good bs) = ind Acc := by
        funext ω
        simp only [ind, hc, not_false_eq_true, and_true]
      rw [this, show ind (fun bs => ¬ Good bs) bs = 1 from by simp [ind, hc], mul_one]
  rw [hprod, expectN_const_mul]
  have hjoint := joint_of_fixed g s
    (fun bs => expect (ind fun ω => ∃ p, Off op (firstTable op z₀ bs) ω p) g s) Good
    (fun bs => expect_nonneg (ind_nonneg _) _ _) (expect (ind Acc) g s) εc hεc hGood K
  have hmass := expect_off_firstTable_le' op z₀ g s K hK
  linarith

end FlockSoundness.Extract
