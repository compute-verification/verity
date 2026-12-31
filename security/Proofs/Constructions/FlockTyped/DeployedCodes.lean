module

import all Init.Data.Nat.Power2.Basic

public import Proofs.Constructions.FlockTyped.ZkHeadline
public import Proofs.Constructions.FlockTyped.DeployedField
public import Proofs.Constructions.FlockTyped.DeployedInner
public import Proofs.Constructions.FlockTyped.DeployedInnerRows
public import Proofs.Constructions.FlockTyped.DeployedOpeningResidual
public import Proofs.Flock.Soundness.ZK.PadNonvanishing40
public import Proofs.Flock.Soundness.Refine.Final

/-! The deployed parameters separate the codes' positions (`codesSeparate`): the pads code's points `j + 1` and level
0's domain points `q` are distinct words, the normalisers are the subspace polynomials' nonzero values, and
`PAD_C + Ŵ_cols` vanishes nowhere on level 0's domain (`padNonvanishing40`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

/-- The pads code's points below 2^13 cover every covered size. -/
theorem innerDepth_le (S : Constraints) (h : S.m ≤ 35) : 2 ^ innerDepth (padCount S) ≤ 2 ^ 13 := by
  have hk : S.kLog ≤ S.m := by simp only [Constraints.m]; omega
  have hf : firstLanes S.m ≤ 6 := by simp only [firstLanes]; split_ifs <;> omega
  have hp : padCount S + innerPadding ≤ 2 ^ 10 := by simp only [padCount, innerPadding]; omega
  rw [← innerDepth_pow]
  have := Nat.nextPowerOfTwo_le hp ⟨10, rfl⟩
  calc _ ≤ 2 ^ 10 * 2 ^ 3 := Nat.mul_le_mul_right _ this
    _ = 2 ^ 13 := by norm_num

theorem toUInt64_inj {a b : ℕ} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) (h : a.toUInt64 = b.toUInt64) : a = b := by
  have := congrArg UInt64.toNat h
  simp only [UInt64.toNat_ofNat', Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at this
  exact this

/-- Level 0's rows and columns at every covered size: one more row bit than column bits, at most 40 columns. -/
theorem level0_shape (m : ℕ) (h₁ : 25 ≤ m) (h₂ : m ≤ 35) :
    (hiddenLevel0 m).d = (hiddenLevel0 m).cols + 1 ∧ (hiddenLevel0 m).cols < 40 := by
  interval_cases m <;> decide

theorem read_omega (q : ℕ) : read (omega q) = FlockLevel3.omega q := rfl

/-- **The deployed parameters separate the codes' positions.** -/
theorem codesSeparate : CodesSeparate omega _root_.Flock.Zk.PAD_C innerPoint := by
  refine ⟨fun S _ hm i hi j hj e => ?_, fun S _ hm j hj e => ?_, fun m h₁ h₂ => ?_⟩
  · have b := innerDepth_le S hm
    have := toUInt64_inj (a := i + 1) (b := j + 1) (by omega) (by omega)
      (congrArg _root_.Flock.F128.lo e)
    omega
  · have b := innerDepth_le S hm
    have := toUInt64_inj (a := j + 1) (b := 0) (by omega) (by omega) (congrArg _root_.Flock.F128.lo e)
    omega
  obtain ⟨hd, hc⟩ := level0_shape m h₁ h₂
  refine ⟨fun p hp p' hp' e => ?_, fun i hi => ?_, fun p hp => ?_⟩
  · exact FlockLevel3.omega_injective 64 le_rfl
      (lt_of_lt_of_le hp (Nat.pow_le_pow_right (by norm_num) (by omega)))
      (lt_of_lt_of_le hp' (Nat.pow_le_pow_right (by norm_num) (by omega))) (congrArg read e)
  · intro e
    rw [← svTable_eq _ (by omega), toList_getD] at e
    have := FlockLevel3.svTable_eval ((hiddenLevel0 m).cols + 1) i (by omega)
    exact FlockLevel3.sPoly_beta_ne_zero i (by omega)
      (this.symm.trans ((congrArg fOf e).trans FlockSoundness.Refine.fOf_zero))
  · intro e
    rw [← whats_get _ _ _ _ (by omega)] at e
    have key := FlockSoundness.ZK.padNonvanishing40 (hiddenLevel0 m).cols hc.le p (hd ▸ hp)
    have w := FlockSoundness.Refine.whats_get ((hiddenLevel0 m).cols + 1) p ((hiddenLevel0 m).cols + 1)
      (hiddenLevel0 m).cols le_rfl (by omega)
    apply key
    show FlockLevel3.What _ (FlockLevel3.omega p) + fOf _root_.Flock.Zk.PAD_C = 0
    rw [← w, add_comm, ← FlockSoundness.Refine.fOf_add, e, FlockSoundness.Refine.fOf_zero]

end Constructions.FlockTyped.Deployed
