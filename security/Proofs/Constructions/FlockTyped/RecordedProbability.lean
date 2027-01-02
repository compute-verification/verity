module
public import Proofs.Constructions.FlockTyped.MaskedChallengeTape

public import Proofs.Constructions.FlockTyped.RecordedKnowledge
public import Proofs.Constructions.FlockTyped.MaskedError
import security.Proofs.Transfer.Finite

/-! Convert the knowledge error on recorded runs from a count to a probability. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

private theorem separate_rates (a b c d e f g h i : ℝ) :
    a + (b + c + (d + e)) + (f + g + h) + i =
      a + (b + d + f + h) + (c + (e + (i + g))) := by ac_rfl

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

/-- Each lost position is charged once, regardless of how many times
it was queried. These terms depend only on public sizes and rerun counts. -/
noncomputable def missingRate (S : Constraints) (u v n : ℕ)
    (budget : Bool × Fin (levelsAt S.m - 1) → ℕ) : ℝ :=
  let caps := Transfer.pairs [false, true] (List.finRange (levelsAt S.m - 1))
  let later := (caps.map fun i =>
    let level := (hiddenSchedule S.m).getD (i.2.val + 1) noLevel
    ((2 ^ level.d : ℕ) : ℝ) / (Real.exp 1 * budget i)).sum
  ((2 ^ innerDepth (padCount S) : ℕ) : ℝ) / (Real.exp 1 * u) + 1 / (Real.exp 1 * v) +
    later + ((2 ^ (hiddenLevel0 S.m).d : ℕ) : ℝ) / (Real.exp 1 * n)

/-- Collision probabilities for the pad columns, seal, first word and
each later cap. The endpoint theorem supplies IsRowCollisionRate for
the later caps. Each entry can have its own computational budget. -/
noncomputable def collisionRates (second : Bool)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (rate : (Cap) → Strategy → ℕ → ℝ) (σ : Strategy)
    (u v n : ℕ) (budget : (Cap) → ℕ) : List ℝ :=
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
  columnCollisionRate sizedNode sizedLeaf 1536 second sent coinList u ::
    sealCollisionRate sizedTau second sent coinList v ::
    (hits trials collision : ℝ) / trials.length ::
    caps.map fun i => rate i σ (budget i)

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
    (hits trials event : ℝ) / trials.length ≤ 1 / 2 ^ 96 + missingRate S u v n budget +
      (collisionRates C s least second d rate σ u v n budget).sum := by
  intro S cs trials
  let sent := (maskedSessionPhase numberCodec 128 digestCodec 512 S).sent d σ
  have many : coinList ≠ [] := List.length_pos_iff.mp (by rw [coinList_length]; positivity)
  have pos : 0 < cs.length := List.length_pos_iff.mpr (masked_session_ne_nil many S)
  have len : trials.length = cs.length * (seqs cs n).length := Transfer.pairs_length _ _
  rw [len]
  let caps := Transfer.pairs [false, true] (List.finRange (levelsAt S.m - 1))
  let later := (caps.map fun i =>
    let level := (hiddenSchedule S.m).getD (i.2.val + 1) noLevel
    ((2 ^ level.d : ℕ) : ℝ) / (Real.exp 1 * budget i) + rate i σ (budget i)).sum
  let recovery := columnRate sizedNode sizedLeaf 1536 second sent coinList u +
    sealRate sizedTau second sent coinList v
  let rows := later + ((2 ^ (hiddenLevel0 S.m).d : ℕ) : ℝ) / (Real.exp 1 * n)
  have bound := sound u v n hu hv hn budget positive
  unfold recordedError at bound
  dsimp only at bound
  rw [Transfer.pairs_length, Nat.add_assoc] at bound
  refine le_trans (divide_trials _ _ _ (padRecoveryCost second sent u v cs.length) _ _ recovery rows
    (by rw [length_seqs]; exact Nat.mul_pos pos (pow_pos pos n)) ?_ (masked_algebra_error S large small regions cs.length) bound) ?_
  · unfold padRecoveryCost recovery
    apply Nat.floor_le
    have denom (k : ℕ) : (0 : ℝ) ≤ Real.exp 1 * k :=
      mul_nonneg (Real.exp_pos _).le (Nat.cast_nonneg _)
    have freq (a b : ℕ) : (0 : ℝ) ≤ (a : ℝ) / b := div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    exact mul_nonneg (add_nonneg
      (add_nonneg (div_nonneg (Nat.cast_nonneg _) (denom u)) (freq _ _))
      (add_nonneg (div_nonneg zero_le_one (denom v)) (freq _ _))) (Nat.cast_nonneg _)
  · dsimp only [missingRate,collisionRates, List.sum_cons,recovery,rows,later,columnRate,sealRate]
    rw [List.sum_map_add,Transfer.pairs_length]
    apply le_of_eq
    apply separate_rates

/-- Charge the actual sum of the collision rates on uniform verifier tapes. -/
theorem recordedWithin.tape_probability (second : Bool)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (rate : (Cap) → Strategy → ℕ → ℝ) (σ : Strategy)
    (event : Message × List Message → Prop)
    (sound : recordedWithin C s least second d rate σ () (fun z =>
      event (Prod.map (maskedChallengeTape (shape)) (List.map (maskedChallengeTape (shape))) z)))
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) (regions : (shape).regions.length ≤ 2 ^ 10)
    (u v n : ℕ) (hu : 0 < u) (hv : 0 < v) (hn : 0 < n)
    (budget : (Cap) → ℕ) (positive : ∀ i, 0 < budget i) :
    let S := shape
    let tapes := seqs [false,true] (maskedChallengeBits S)
    let trials := Transfer.pairs tapes (seqs tapes n)
    (hits trials event : ℝ) / trials.length ≤ 1 / 2 ^ 96 + missingRate S u v n budget +
      (collisionRates C s least second d rate σ u v n budget).sum := by
  intro S tapes trials
  have perm := masked_verifier_tapes S n
  rw [← perm.length_eq,List.length_map]
  let encode := Prod.map (maskedChallengeTape S) (List.map (maskedChallengeTape S))
  let cs := everyMaskedSession coinList S
  have same : hits trials event = hits ((Transfer.pairs cs (seqs cs n)).map encode) event := by
    unfold hits
    exact perm.symm.countP_eq _
  rw [same,hits_map]
  exact recordedWithin.probability C s least second d rate σ _ sound large small regions
    u v n hu hv hn budget positive

/-- The knowledge error for uniform verifier bits and n independent
reruns. Each collision experiment has success at most κ. This assumption
concerns the particular prover and the specified comparison budgets. -/
theorem recordedWithin.of_collision_bound (second : Bool)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (rate : (Cap) → Strategy → ℕ → ℝ) (σ : Strategy)
    (event : Message × List Message → Prop)
    (sound : recordedWithin C s least second d rate σ () (fun z =>
      event (Prod.map (maskedChallengeTape (shape)) (List.map (maskedChallengeTape (shape))) z)))
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) (regions : (shape).regions.length ≤ 2 ^ 10)
    (u v n : ℕ) (hu : 0 < u) (hv : 0 < v) (hn : 0 < n)
    (budget : (Cap) → ℕ) (positive : ∀ i, 0 < budget i)
    {κ : ℝ} (bounded : ∀ p ∈ collisionRates C s least second d rate σ u v n budget, p ≤ κ) :
    let S := shape
    let tapes := seqs [false,true] (maskedChallengeBits S)
    let trials := Transfer.pairs tapes (seqs tapes n)
    (hits trials event : ℝ) / trials.length ≤ 1 / 2 ^ 96 + missingRate S u v n budget +
      ↑(3 + 2 * (levelsAt S.m - 1) : ℕ) * κ := by
  have h := List.sum_le_length_nsmul _ _ bounded
  rw [nsmul_eq_mul] at h
  have len : (collisionRates C s least second d rate σ u v n budget).length =
      3 + 2 * (levelsAt (shape).m - 1) := by
    simp only [collisionRates,List.length_cons,List.length_map,Transfer.pairs_length,
      List.length_finRange,List.length_nil]
    omega
  rw [len] at h
  exact (recordedWithin.tape_probability C s least second d rate σ _ sound large small regions
    u v n hu hv hn budget positive).trans (add_le_add le_rfl h)

end Constructions.FlockTyped.Deployed
