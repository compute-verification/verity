module

public import Proofs.Constructions.FlockTyped.RecordedKnowledge
public import Proofs.Constructions.FlockTyped.MaskedError
import security.Proofs.Transfer.Finite

/-! Convert the knowledge error on recorded runs from a count to a probability. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

private theorem divide_trials (N seeds hits pads algebra collisions : ℕ)
    (recovery rows : ℝ) (positive : 0 < N * seeds)
    (recover : (pads : ℝ) ≤ recovery * N)
    (few : algebra * 2 ^ 96 ≤ N)
    (bound : (hits : ℝ) ≤ ↑(seeds * (pads + algebra)) +
      (rows * ↑(N * seeds) + collisions)) :
    (hits : ℝ) / ↑(N * seeds) ≤ 1 / 2 ^ 96 + recovery + rows + collisions / ↑(N * seeds) := by
  have pos : (0 : ℝ) < ↑(N * seeds) := by exact_mod_cast positive
  have small : (algebra : ℝ) ≤ 1 / 2 ^ 96 * N := by
    rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ (by positivity)]
    exact_mod_cast few
  rw [div_le_iff₀ pos, add_mul, div_mul_cancel₀ _ pos.ne']
  refine bound.trans ?_
  push_cast
  have h := mul_le_mul_of_nonneg_left (add_le_add recover small) (Nat.cast_nonneg (α := ℝ) seeds)
  linarith only [h]

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

local notation "Cap" => Bool × Fin (levelsAt (Constraints.m (constraints C s least)) - 1)
local notation "Draw" => MaskedSessionCoins F128 (constraints C s least)

/-- One live run with n independent reruns. Only the first term is
algebraic. Each remaining term charges missing or conflicting openings. -/
theorem recordedWithin.probability (second : Bool)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (rate : (Cap) → Strategy → ℕ → ℝ) (σ : Strategy)
    (event : (Draw) × List (Draw) → Prop)
    (sound : recordedWithin C s least second d rate σ () event)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) (regions : (shape).regions.length ≤ 2 ^ 10)
    (u v n : ℕ) (hu : 0 < u) (hv : 0 < v) (hn : 0 < n)
    (budget : (Cap) → ℕ) (positive : ∀ i, 0 < budget i) :
    let S := shape
    let cs := everyMaskedSession coinList S
    let trials := Transfer.pairs cs (seqs cs n)
    let sent := (maskedSessionPhase numberCodec 128 digestCodec 512 S).sent d σ
    let answers := fun c => maskedEntries low c
      (maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ c)
    let lv := hiddenLevel0 S.m
    let collision := fun t : (Draw) × List (Draw) =>
      (findRowCollision sizedNode sizedLeaf 1536 lv (2 ^ lv.lanes + extraLanes) 0
        (t.2.flatMap answers) (answers t.1)).isSome = true
    let caps := Transfer.pairs [false, true] (List.finRange (levelsAt S.m - 1))
    let later := (caps.map fun i =>
      let level := (hiddenSchedule S.m).getD (i.2.val + 1) noLevel
      ((2 ^ level.d : ℕ) : ℝ) / (Real.exp 1 * budget i) + rate i σ (budget i)).sum
    (hits trials event : ℝ) / trials.length ≤ 1 / 2 ^ 96 +
      (columnRate sizedNode sizedLeaf 1536 second sent coinList u +
        sealRate sizedTau second sent coinList v) +
      (later + ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n)) +
      (hits trials collision : ℝ) / trials.length := by
  intro S cs trials sent answers lv collision caps later
  have many : coinList ≠ [] := List.length_pos_iff.mp (by rw [coinList_length]; positivity)
  have pos : 0 < cs.length := List.length_pos_iff.mpr (masked_session_ne_nil many S)
  have len : trials.length = cs.length * (seqs cs n).length := Transfer.pairs_length _ _
  rw [len]
  refine divide_trials _ _ _ (padRecoveryCost second sent u v cs.length) _ _ _ _
    (by rw [length_seqs]; exact Nat.mul_pos pos (pow_pos pos n)) ?_ (masked_algebra_error S large small regions cs.length) ?_
  · unfold padRecoveryCost
    apply Nat.floor_le
    have denom (k : ℕ) : (0 : ℝ) ≤ Real.exp 1 * k :=
      mul_nonneg (Real.exp_pos _).le (Nat.cast_nonneg _)
    have freq (a b : ℕ) : (0 : ℝ) ≤ (a : ℝ) / b := div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    exact mul_nonneg (add_nonneg
      (add_nonneg (div_nonneg (Nat.cast_nonneg _) (denom u)) (freq _ _))
      (add_nonneg (div_nonneg zero_le_one (denom v)) (freq _ _))) (Nat.cast_nonneg _)
  · have bound := sound u v n hu hv hn budget positive
    unfold recordedError at bound
    dsimp only at bound
    rw [Transfer.pairs_length, Nat.add_assoc] at bound
    exact bound

end Constructions.FlockTyped.Deployed
