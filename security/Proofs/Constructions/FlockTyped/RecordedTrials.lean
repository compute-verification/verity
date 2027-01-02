module

public import Proofs.Constructions.FlockTyped.PassingPads
public import Proofs.Constructions.FlockTyped.MaskedTrials
import security.Proofs.Transfer.Finite

/-! Knowledge error on the verifier’s parsed replies. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

/-- A count on pairs of a live session and a list of reruns. -/
noncomputable def recordedError {S : Constraints} (second : Bool)
    (read : MaskedSessionCoins F128 S → Option (MaskedSessionResponse (ByteDigest 64) F128 S))
    (u v n : ℕ) (error : ℝ) : ℝ :=
    let cs := everyMaskedSession coinList S
    let lv := fun l => (hiddenSchedule S.m).getD l noLevel
    let size := fun l => 2 ^ (lv l).lanes + if l = 0 then extraLanes else 0
    let answers := fun c => maskedEntries low c (read c)
    let root := fun seed : List (MaskedSessionCoins F128 S) => seed.flatMap answers
    let seeds := seqs cs n
    let trials := Transfer.pairs cs seeds
    ↑(seeds.length * (padRecoveryCost second read u v cs.length +
        sessionPadCost S cs.length + maskedAlgebraCost S cs.length)) +
      ((error + ((2 ^ (lv 0).d : ℕ) : ℝ) / (Real.exp 1 * n)) * trials.length +
        hits trials (fun t => (findRowCollision sizedNode sizedLeaf 1536 (lv 0) (size 0) 0
          (root t.2) (answers t.1)).isSome))

/-- The pad openings and later words occur only in the bound.
The extractor reads only challenges and the corresponding parsed replies. -/
theorem recorded_trials (second : Bool) (σ : Strategy)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (shaped : (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d)
    (read : MaskedSessionCoins F128 (shape) → Option (MaskedSessionResponse (ByteDigest 64) F128 (shape)))
    (agrees : ∀ (c : MaskedSessionCoins F128 (shape)), c.Fit →
      read c = maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ c)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35)
    (later : Bool × Fin (levelsAt (shape).m - 1) →
      MaskedSessionCoins F128 (shape) → List (Entry (ByteDigest 64)))
    (stable : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b)
    (u v : ℕ) (hu : 0 < u) (hv : 0 < v) (n : ℕ) (pos : 0 < n) (error : ℝ) :
    let S := shape
    let cs := everyMaskedSession coinList S
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ
    let lv := fun l => (hiddenSchedule S.m).getD l noLevel
    let rep := if second then 1 else 0
    let seeds := seqs cs n
    let trials := Transfer.pairs cs seeds
    (hits cs (fun c => ∃ i : Bool × Fin (levelsAt S.m - 1),
      rowDisagrees sizedNode sizedLeaf 1536 (lv (i.2.val + 1)) (2 ^ (lv (i.2.val + 1)).lanes)
        (i.2.val + 1) (later i c) (laterEntries low i.1 c (read c))) : ℝ) ≤ error * cs.length →
    (hits trials (fun t => ∃ m, run t.1 = some m ∧
      maskedFlock D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
        sizedNode sizedLeaf sizedTau 1536 innerPoint low s m t.1 = true ∧
      ¬ ∃ a, (maskedExtractor sizedNode sizedLeaf 1536 Flock.Zk.PAD_C rep (decode C s least) t.2).extract
        (fun c => (c, run c)) = some a ∧ Relation D RowOp.eval commit s.toCircuitStatement a) : ℝ) ≤
      recordedError second read u v n error := by
  intro S cs run lv rep seeds trials bound
  unfold recordedError
  dsimp only
  obtain ⟨pads, pad⟩ := passing_pads C s least second σ d shaped read agrees large small u v hu hv
  have rows : (hits cs (fun c => ∃ i : Bool × Fin (levelsAt S.m - 1),
      rowDisagrees sizedNode sizedLeaf 1536 (lv (i.2.val + 1)) (2 ^ (lv (i.2.val + 1)).lanes)
        (i.2.val + 1) (later i c) (laterEntries low i.1 c (run c))) : ℝ) ≤ error * cs.length := by
    refine le_trans (Nat.cast_le.mpr (hits.mono_mem _ ?_)) bound
    intro c hc
    rw [agrees _ (fit_maskedSession hc)]
    exact id
  have trialsBound := masked_trials D RowOp.eval commit setup (decode C · least)
    (decode_correct C least) s Flock.Zk.PAD_C second sizedNode sizedLeaf sizedTau 1536 innerPoint
    numberCodec 128 digestCodec 512 σ d shaped large small later stable pads n pos error rows
  refine trialsBound.trans (add_le_add (Nat.cast_le.mpr
    (Nat.mul_le_mul_left _ (Nat.add_le_add_right pad _))) (add_le_add le_rfl ?_))
  apply Nat.cast_le.mpr
  apply hits.mono_mem
  intro t ht
  obtain ⟨hc,hs⟩ := Transfer.pairs_mem.mp ht
  have same : t.2.flatMap (fun c => maskedEntries low c (read c)) =
      t.2.flatMap (fun c => maskedEntries low c (run c)) := by
    apply List.flatMap_congr
    intro c h
    rw [agrees _ (fit_maskedSession (((mem_seqs cs).mp hs).2 _ h))]
  rw [same,agrees _ (fit_maskedSession hc)]
  exact id

end Constructions.FlockTyped.Deployed
