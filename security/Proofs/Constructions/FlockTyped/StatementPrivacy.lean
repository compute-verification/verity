module

public import Proofs.Constructions.FlockTyped.StatementLaw
public import Proofs.Constructions.FlockTyped.StatementMask
public import Proofs.Constructions.FlockTyped.ZkHeadline

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit) (least : ℕ)

/-- The region bits come straight from the statement, even for an invalid opening. -/
theorem encode_regionsPublic (a : Opening D (Blind := Bits blindBits)) :
    RegionsPublic (constraints C s least) (encode C s least a) := by
  apply RegionsPublic.of_bits
  apply region_bits
  intro o p i hi
  rw [encode_column C s least a o _ (digestColumn_bound C s p.isLt hi), value]
  by_cases h : i < width
  · rw [place_digest C s _ p ⟨i, h⟩, dite_eq_left h]
  · rw [place_pad C s _ p.isLt hi h, dite_eq_right h]

/-- A block contributes 64 mask words. Eight blocks give the 512 words
required by the privacy proof. -/
theorem covered_iff :
    Covered D commit (constraints C · least) (maskSlot C) s ↔
      25 ≤ least ∧ least ≤ 35 ∧ blockLog C s + 3 ≤ least := by
  have words : 512 ≤ 2 ^ (constraints C s least).blocksLog * 2 ^ ((maskSlot C s).log - 7) ↔
      blockLog C s + 3 ≤ least :=
    mask_capacity_iff C s least 3 (by decide)
  constructor
  · rintro ⟨_, ⟨_, _, _, n⟩, _, lo, hi⟩
    rw [constraints_m] at lo hi
    have := words.mp n
    omega
  · rintro ⟨lo, hi, n⟩
    refine ⟨?_, ⟨?_, (by decide : 7 ≤ 13), mask_le C s, words.mpr n⟩,
      maskSlot_unread C s least, le_constraints_m C s lo, ?_⟩
    · intro R mem j hj
      obtain ⟨p, -, rfl⟩ := List.mem_map.mp mem
      exact (digestRegion_free ..).mpr (hj.trans_le (le_max_left _ _))
    · simp only [maskSlot, maskSlotAt, maskLog]
      omega
    · rw [constraints_m]
      omega

end Constructions.FlockTyped
