module

public import Proofs.Constructions.FlockTyped.MaskedPads
public import Proofs.Constructions.FlockTyped.PadParameters
public import Proofs.Constructions.FlockTyped.MaskedRecorded
import security.Proofs.Transfer.Finite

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

private theorem inner_pos {F : Type} (xs : List F) (many : 0 < xs.length) :
    0 < (everyInner xs).length := by
  simp only [everyInner_eq, List.length_map, Transfer.pairs_length, length_draws, length_seqs]
  positivity

theorem passing_pads (second : Bool) (σ : Strategy)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (shaped : (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35)
    (pool : LinkPoints F128 (shape) → MaskedCoins F128 (shape) → List (MaskedSessionCoins F128 (shape)))
    (seals : LinkPoints F128 (shape) → MaskedCoins F128 (shape) → RepetitionCoins F128 (shape) →
      Wide F128 × Wide F128 → F128 → (Fin 10 → F128) → List (F128 × List Bool)) :
    let S := shape
    let cs := everyMaskedSession coinList S
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s σ
    let sent := (maskedSessionPhase numberCodec 128 digestCodec 512 S).sent d σ
    let pass := fun c m => maskedFlock D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
      sizedNode sizedLeaf sizedTau 1536 innerPoint low s m c = true
    ∃ pads, hits cs (fun c => ∃ m, run c = some m ∧ pass c m ∧ InvalidPads second pads c m) ≤
      hits cs (fun c => ∃ m, run c = some m ∧ pass c m ∧
        ¬ PadsRecovered sizedNode sizedLeaf sizedTau 1536 second sent pool seals c) +
      sessionPadCost S cs.length := by
  intro S cs run sent pass
  obtain ⟨dom, points, fits, radius, limit, uniform⟩ := pad_parameters S large small
  obtain ⟨pads, bound⟩ := masked_pad_count numberCodec 128 digestCodec 512 Flock.Zk.PAD_C
    sizedNode sizedLeaf sizedTau 1536 innerPoint second σ d shaped pool seals dom points fits
    (7 / 16) radius _ limit coinList coinList_nodup uniform
  have pos := inner_pos coinList (by rw [coinList_length]; positivity)
  refine ⟨pads, (hits.split cs ?_).trans (Nat.add_le_add le_rfl ((Nat.le_div_iff_mul_le pos).mpr bound))⟩
  rintro c ⟨m, parsed, ok, invalid⟩
  by_cases recovered : PadsRecovered sizedNode sizedLeaf sizedTau 1536 second sent pool seals c
  · have eq : sent c = m :=
      masked_sent_reads numberCodec 128 digestCodec 512 D commit setup s σ c d m shaped parsed
    subst m
    have test := maskedFlock_repetition D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
      sizedNode sizedLeaf sizedTau 1536 innerPoint low s (sent c) c second ok
    exact .inr ⟨test.1, test.2, invalid, recovered⟩
  · exact .inl ⟨m, parsed, ok, recovered⟩

end Constructions.FlockTyped.Deployed
