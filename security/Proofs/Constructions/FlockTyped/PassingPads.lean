module

public import Proofs.Constructions.FlockTyped.MaskedAllRows
public import Proofs.Constructions.FlockTyped.PadRecovery
public import Proofs.Constructions.FlockTyped.PadParameters
public import Proofs.Constructions.FlockTyped.MaskedExtract
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.StatementLaw
public import Proofs.Constructions.FlockTyped.SessionSupport

/-! Invalid pads in parsed, passing sessions. -/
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

noncomputable def sessionPadCost (S : Constraints) (count : ℕ) :=
  let N := 2 ^ innerDepth (padCount S)
  count * padCost S coinList (9 * N / 16) / (everyInner coinList).length

noncomputable def padRecoveryCost {S : Constraints} (second : Bool)
    (read : MaskedSessionCoins F128 S → Option (MaskedSessionResponse (ByteDigest 64) F128 S))
    (u v count : ℕ) :=
  ⌊(columnRate sizedNode sizedLeaf 1536 second read coinList u +
    sealRate sizedTau second read coinList v) * count⌋₊

theorem passing_pads (second : Bool) (σ : Strategy)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (shaped : (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d)
    (read : MaskedSessionCoins F128 (shape) → Option (MaskedSessionResponse (ByteDigest 64) F128 (shape)))
    (agrees : ∀ (c : MaskedSessionCoins F128 (shape)), c.Fit → read c = maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ c)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35)
    (u v : ℕ) (hu : 0 < u) (hv : 0 < v) :
    let S := shape
    let cs := everyMaskedSession coinList S
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ
    let pass := fun c m => maskedFlock D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
      sizedNode sizedLeaf sizedTau 1536 innerPoint low s m c = true
    ∃ pads, hits cs (fun c => ∃ m, run c = some m ∧ pass c m ∧ InvalidPads second pads c m) ≤
      padRecoveryCost second read u v cs.length +
      sessionPadCost S cs.length := by
  intro S cs run pass
  let sent := (maskedSessionPhase numberCodec 128 digestCodec 512 S).sent d σ
  have many : coinList ≠ [] := List.length_pos_iff.mp (by rw [coinList_length]; positivity)
  obtain ⟨pool, seals, recoveredBound⟩ := pad_recovery sizedNode sizedLeaf sizedTau 1536 second
    read numberCodec 128 digestCodec 512 σ d shaped (fun c m fit parsed =>
      masked_sent_reads numberCodec 128 digestCodec 512 D commit setup s σ c d m shaped
        ((agrees c fit).symm.trans parsed)) coinList (masked_session_ne_nil many S) u v hu hv
  obtain ⟨dom, points, fits, radius, limit, uniform⟩ := pad_parameters S large small
  obtain ⟨pads, bound⟩ := masked_pad_count numberCodec 128 digestCodec 512 Flock.Zk.PAD_C
    sizedNode sizedLeaf sizedTau 1536 innerPoint second σ d shaped read pool seals dom points fits
    (7 / 16) radius _ limit coinList coinList_nodup uniform
  have pos := List.length_pos_iff.mpr (inner_ne_nil many)
  refine ⟨pads, (hits.mono_mem cs (c := fun c => c.Fit ∧ ∃ m, run c = some m ∧ pass c m ∧ InvalidPads second pads c m)
    (fun _ hc h => ⟨fit_maskedSession hc,h⟩)).trans ((hits.split cs ?_).trans
    (Nat.add_le_add (Nat.le_floor recoveredBound) ((Nat.le_div_iff_mul_le pos).mpr bound)))⟩
  rintro c ⟨fit, m, parsed, ok, invalid⟩
  have eq : sent c = m :=
    masked_sent_reads numberCodec 128 digestCodec 512 D commit setup s σ c d m shaped parsed
  subst m
  have read_ok := (agrees c fit).trans parsed
  have test := maskedFlock_repetition D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
    sizedNode sizedLeaf sizedTau 1536 innerPoint low s (sent c) c second ok
  by_cases recovered : PadsRecovered sizedNode sizedLeaf sizedTau 1536 second sent read pool seals c
  · exact .inr ⟨read_ok, test.1, test.2, invalid, recovered⟩
  · refine .inl ⟨fit, read_ok, ?_, recovered⟩
    have inner := (checkMaskedRepetition_inner lagrange skip pinned packing omega Flock.Zk.PAD_C
      sizedNode sizedLeaf sizedTau 1536 innerPoint low _ _ _ _ _ _ test.1 test.2).2
    simp only [checkInner, Bool.and_eq_true, beq_iff_eq] at inner
    exact inner.1.2

end Constructions.FlockTyped.Deployed
