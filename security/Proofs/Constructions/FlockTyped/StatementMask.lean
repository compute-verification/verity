module

public import Proofs.Constructions.FlockTyped.StatementLayout

/-! The mask slot of a circuit statement's constraints: whole words that no other row, pin or region reads
(`maskSlot_unread`), as every law of masked Flock asks. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit)

/-- The encoder reserves 64 words per block. Count a positive number
of extra block bits directly from the requested table size. -/
theorem mask_capacity_iff (least b : ℕ) (positive : 0 < b) :
    2 ^ b * 64 ≤ 2 ^ (constraints C s least).blocksLog * 2 ^ ((maskSlot C s).log - 7) ↔
      blockLog C s + b ≤ least := by
  change 2 ^ b * 64 ≤ 2 ^ (least - blockLog C s) * 64 ↔ _
  rw [Nat.mul_le_mul_right_iff (by decide : 0 < 64), Nat.pow_le_pow_iff_right (by decide : 1 < 2)]
  omega

theorem maskSlot_has (c : ℕ) : (maskSlot C s).has c = true ↔
    (maskSlot C s).start ≤ c ∧ c < (maskSlot C s).start + 2 ^ maskLog := by
  rw [MaskSlot.has, Bool.and_eq_true, decide_eq_true_iff, decide_eq_true_iff]; rfl

theorem place_mask {c : ℕ} (h : (maskSlot C s).has c = true) : place C s (portSizes C s) c = .mask := by
  have low := ((maskSlot_has C s c).mp h).1
  have columns := columns_le_mask C s
  have pos := gatesAt_pos s
  unfold portsAt at columns
  unfold place
  rw [ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
    List.locate_eq_none_iff.mpr (show (portSizes C s).sum ≤ c - portsAt s by unfold portsAt; omega)]
  exact ite_eq_left h

theorem gateRow_reads {i : ℕ} (g : Gate RowOp i) (self : ℕ) (column : Fin i → ℕ) (start : ℕ) (pos : 0 < start)
    (low : ∀ j, column j < start) : ∀ e, e ∈ (gateRow g self column).1 ∨ e ∈ (gateRow g self column).2 → e = self ∨ e < start := by
  intro e he
  cases g with
  | input => simp [gateRow] at he; omega
  | apply op source =>
    cases op with
    | one => simp [gateRow, RowOp.row] at he; omega
    | product a b =>
      simp only [gateRow, RowOp.row, List.mem_ofFn] at he
      rcases he with ⟨j, rfl⟩ | ⟨j, rfl⟩ <;> exact .inr (low _)

/-- The column of any gate of a port's circuit is below the mask slot. -/
theorem portColumn_lt_mask (p : Fin s.ports.length) (g : (portCircuit C s p).Gate) :
    portColumn s (portSizes C s) p g < (maskSlot C s).start :=
  (portColumn_lt_ports C s p g).trans_le (columns_le_mask C s)

/-- A row reads its own column and columns below the mask slot. -/
theorem row_reads (c e : ℕ) (he : e ∈ (row C s (portSizes C s) c).1 ∨ e ∈ (row C s (portSizes C s) c).2) :
    e = c ∨ e < (maskSlot C s).start := by
  have columns := columns_le_mask C s
  have pos : 0 < (maskSlot C s).start := by have := gatesAt_pos s; unfold portsAt at columns; omega
  have gates (g : D.Gate) : gateColumn s g < (maskSlot C s).start := by
    have := g.isLt; unfold portsAt at columns; unfold gateColumn; omega
  unfold row at he
  split at he
  · simp at he; omega
  · simp at he
  · simp at he; omega
  · next p i _ =>
    simp only [List.mem_singleton] at he
    rcases he with rfl | rfl
    · exact .inr (portColumn_lt_mask C s p _)
    · exact .inr pos
  · split at he
    · exact gateRow_reads _ _ _ _ pos (fun j => gates _) e he
    · simp at he; omega
  · next p g _ =>
    exact gateRow_reads _ _ _ _ pos (fun j => portColumn_lt_mask C s p ⟨j, j.isLt.trans g.isLt⟩) e he

/-- **Masked Flock's hypothesis**: the constraints do not read the mask slot. -/
theorem maskSlot_unread (least : ℕ) : (maskSlot C s).Unread (constraints C s least) := by
  have columns := columns_le_mask C s
  have pos : 0 < (maskSlot C s).start := by have := gatesAt_pos s; unfold portsAt at columns; omega
  have inBlock := mask_le C s
  let column (c : ℕ) : Fin (2 ^ blockLog C s) := ⟨c % 2 ^ blockLog C s, Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  have single (c j : Fin (2 ^ blockLog C s)) : rowBit [c] j = decide (j = c) := by
    by_cases h : j = c
    · subst h; simp [rowBit]
    · simp [rowBit, Ne.symm h, h]
  have unread (i c : Fin (2 ^ blockLog C s)) (hc : (maskSlot C s).has c = true) (hi : (maskSlot C s).has i = false)
      (l : List ℕ) (reads : ∀ e ∈ l, e = i.val ∨ e < (maskSlot C s).start) : rowBit (l.map column) c = false := by
    have := (maskSlot_has C s c).mp hc
    have absent : c ∉ l.map column := fun mem => by
      obtain ⟨e, he, rfl⟩ := List.mem_map.mp mem
      have bound : e < 2 ^ blockLog C s := by
        rcases reads e he with rfl | h
        · exact i.isLt
        · omega
      simp only [column, Nat.mod_eq_of_lt bound] at hc this
      rcases reads e he with rfl | h
      · rw [hc] at hi; cases hi
      · omega
    simp [rowBit, List.count_eq_zero_of_not_mem absent]
  have outside {c : ℕ} (h : c < (maskSlot C s).start) : (maskSlot C s).has c = false := by
    rw [Bool.eq_false_iff, ne_eq, maskSlot_has]; omega
  refine ⟨fun c hc => ?_, fun i c hc hi => ⟨?_, ?_⟩, ?_, fun R mem c i at_ => ?_⟩
  · have here : row C s (portSizes C s) c = ([c.val], [0]) := by rw [row, place_mask C s hc]
    have self : column c = c := Fin.ext (Nat.mod_eq_of_lt c.isLt)
    constructor <;> intro j
    · show rowBit ((row C s (portSizes C s) c).1.map column) j = _
      rw [here, List.map_singleton, self]; exact single c j
    · show rowBit ((row C s (portSizes C s) c).2.map column) j = _
      rw [here]; exact single (column 0) j
  · exact unread i c hc hi _ fun e he => row_reads C s i e (.inl he)
  · exact unread i c hc hi _ fun e he => row_reads C s i e (.inr he)
  · show (maskSlot C s).has (0 % 2 ^ blockLog C s) = false
    rw [Nat.zero_mod]; exact outside pos
  · obtain ⟨p, -, rfl⟩ := List.mem_map.mp mem
    have hi : i.val < 2 ^ digestLog width := i.isLt.trans_eq (congrArg (2 ^ ·) (digestRegion_length ..))
    have at_c := (digestRegion_at _ _ _ _ c i (digestColumn_bound C s p.isLt hi) at_).2
    refine outside ?_
    have := digestColumn_lt s p.isLt hi
    unfold portsAt at columns
    omega

end Constructions.FlockTyped
