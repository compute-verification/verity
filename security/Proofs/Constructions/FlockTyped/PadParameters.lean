module

public import Proofs.Constructions.FlockTyped.DeployedCodes
public import Proofs.Constructions.FlockTyped.DeployedCoins
import Proofs.Flock.Soundness.Discharge.ZkSession.Numbers

/-! The evaluation domain, decoding radius and column positions for the pad argument. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Code
open _root_.Flock (F128)
open scoped NNReal

theorem pad_parameters (S : Constraints) (large : 25 ≤ S.m) (small : S.m ≤ 35) :
    let N := 2 ^ innerDepth (padCount S)
    let L := padCount S + innerPadding
    ∃ dom : Fin N ↪ F128, (∀ j, dom j = innerPoint j) ∧ L ≤ N ∧
      (7 / 16 : ℝ≥0) ≤ relativeUniqueDecodingRadius (ReedSolomon.code dom L : Set (Fin N → F128)) ∧
      (∀ m : ℕ, (m : ℝ≥0) < (1 - 7 / 16) * N → m ≤ 9 * N / 16) ∧
      ∀ v < N, hits coinList (fun x => low x % N = v) * N = coinList.length := by
  intro N L
  let dom : Fin N ↪ F128 := ⟨fun j => innerPoint j, fun i j eq =>
    Fin.ext (codesSeparate.1 S large small i i.isLt j j.isLt eq)⟩
  have rate : 8 * L ≤ N := by
    unfold N
    rw [← innerDepth_pow]
    have le := Nat.le_nextPowerOfTwo L
    change 8 * L ≤ L.nextPowerOfTwo * 2 ^ 3
    omega
  let : NeZero L := ⟨by unfold L innerPadding; omega⟩
  refine ⟨dom, fun _ => rfl, by omega, FlockSoundness.Discharge.ZkSession.relUDR_ge_m1 dom rate, ?_, ?_⟩
  · intro m lt
    rw [Nat.le_div_iff_mul_le (by decide)]
    have frac : (1 - 7 / 16 : ℝ≥0) = 9 / 16 := by
      apply NNReal.eq
      rw [NNReal.coe_sub (by rw [div_le_iff₀ (by norm_num)]; norm_num : (7 / 16 : ℝ≥0) ≤ 1)]
      norm_num
    rw [frac, div_mul_eq_mul_div, lt_div_iff₀ (by norm_num)] at lt
    exact_mod_cast lt.le
  · apply coinList_uniform
    by_contra! gt
    have h := (Nat.pow_le_pow_right (n := 2) (by decide) gt.le).trans (innerDepth_le S small)
    exact (by decide : ¬ (2 : ℕ) ^ 64 ≤ 2 ^ 13) h

end Constructions.FlockTyped.Deployed
