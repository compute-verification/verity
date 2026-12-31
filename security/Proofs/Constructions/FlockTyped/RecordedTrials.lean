module

public import Proofs.Constructions.FlockTyped.PassingPads
public import Proofs.Constructions.FlockTyped.MaskedTrials
import security.Proofs.Transfer.Finite

/-! Knowledge error on the messages delivered to the executable verifier. -/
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
noncomputable def recordedError (second : Bool) (σ : Strategy)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (pool : LinkPoints F128 (shape) → MaskedCoins F128 (shape) → List (MaskedSessionCoins F128 (shape)))
    (seals : LinkPoints F128 (shape) → MaskedCoins F128 (shape) → RepetitionCoins F128 (shape) →
      Wide F128 × Wide F128 → F128 → (Fin 10 → F128) → List (F128 × List Bool))
    (n : ℕ) (error : ℝ) : ℝ :=
    let S := shape
    let cs := everyMaskedSession coinList S
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ
    let sent := (maskedSessionPhase numberCodec 128 digestCodec 512 S).sent d σ
    let pass := fun c m => maskedFlock D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
      sizedNode sizedLeaf sizedTau 1536 innerPoint low s m c = true
    let lv := fun l => (hiddenSchedule S.m).getD l noLevel
    let size := fun l => 2 ^ (lv l).lanes + if l = 0 then extraLanes else 0
    let answers := fun c => maskedEntries low c (run c)
    let root := fun seed : List (MaskedSessionCoins F128 S) => seed.flatMap answers
    let seeds := seqs cs n
    let trials := Transfer.pairs cs seeds
    ↑(seeds.length * (hits cs (fun c => ∃ m, run c = some m ∧ pass c m ∧
        ¬ PadsRecovered sizedNode sizedLeaf sizedTau 1536 second sent pool seals c) +
        sessionPadCost S cs.length + maskedAlgebraCost S cs.length)) +
      ((error + ((2 ^ (lv 0).d : ℕ) : ℝ) / (Real.exp 1 * n)) * trials.length +
        hits trials (fun t => (findRowCollision sizedNode sizedLeaf 1536 (lv 0) (size 0) 0
          (root t.2) (answers t.1)).isSome))

/-- The pad openings and later words occur only in the bound.
The extractor obtains its input from recorded messages alone. -/
theorem recorded_trials (second : Bool) (σ : Strategy)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (shaped : (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35)
    (later : Bool × Fin (levelsAt (shape).m - 1) →
      MaskedSessionCoins F128 (shape) → List (Entry (ByteDigest 64)))
    (stable : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b)
    (pool : LinkPoints F128 (shape) → MaskedCoins F128 (shape) → List (MaskedSessionCoins F128 (shape)))
    (seals : LinkPoints F128 (shape) → MaskedCoins F128 (shape) → RepetitionCoins F128 (shape) →
      Wide F128 × Wide F128 → F128 → (Fin 10 → F128) → List (F128 × List Bool))
    (n : ℕ) (pos : 0 < n) (error : ℝ) :
    let S := shape
    let cs := everyMaskedSession coinList S
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ
    let lv := fun l => (hiddenSchedule S.m).getD l noLevel
    let rep := if second then 1 else 0
    let seeds := seqs cs n
    let trials := Transfer.pairs cs seeds
    (hits cs (fun c => ∃ i : Bool × Fin (levelsAt S.m - 1),
      rowDisagrees sizedNode sizedLeaf 1536 (lv (i.2.val + 1)) (2 ^ (lv (i.2.val + 1)).lanes)
        (i.2.val + 1) (later i c) (laterEntries low i.1 c (run c))) : ℝ) ≤ error * cs.length →
    (hits trials (fun t => maskedPasses C s least (maskedRecorded C s least σ t.1).2 ∧
      ¬ ∃ a, (recordedExtractor C s least rep t.2).extract (maskedRecorded C s least σ) = some a ∧
        Relation D RowOp.eval commit s.toCircuitStatement a) : ℝ) ≤
      recordedError C s least second σ d pool seals n error := by
  intro S cs run lv rep seeds trials bound
  unfold recordedError
  obtain ⟨pads, pad⟩ := passing_pads C s least second σ d shaped large small pool seals
  have trialsBound := masked_trials D RowOp.eval commit setup (decode C · least)
    (decode_correct C least) s Flock.Zk.PAD_C second sizedNode sizedLeaf sizedTau 1536 innerPoint
    numberCodec 128 digestCodec 512 σ d shaped large small later stable pads n pos error bound
  refine le_trans ?_ (trialsBound.trans (add_le_add_left (Nat.cast_le.mpr
    (Nat.mul_le_mul_left _ (Nat.add_le_add_right pad _))) _))
  apply Nat.cast_le.mpr
  refine hits.mono_mem trials ?_
  rintro ⟨c, seed⟩ mem ⟨ok, failed⟩
  have fit := fit_maskedSession (Transfer.pairs_mem.mp mem).1
  have parsed := (masked_recorded_iff C s least σ c fit).mp ok
  change (run c).any _ = true at parsed
  change ¬ ∃ a, (recordedExtractor C s least rep seed).extract (maskedRecorded C s least σ) =
    some a ∧ Relation D RowOp.eval commit s.toCircuitStatement a at failed
  rw [recordedExtractor_eq] at failed
  obtain ⟨m, h, valid⟩ := (Option.any_eq_true _ _).mp parsed
  exact ⟨m, h, valid, failed⟩

end Constructions.FlockTyped.Deployed
