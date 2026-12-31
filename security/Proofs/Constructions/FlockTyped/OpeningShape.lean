module

public import Proofs.Constructions.FlockTyped.OpeningJoin

/-! The opening's shapes, at a field of characteristic 2: a level's cap is within its codeword, a tape that holds the
salts gives every level salts of its rows' many and of `saltBits` bits, the rounds send one message a coin, and the
check's `level` carries the coins it reads. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

theorem Level.cap_le (lv : Level) : lv.cap ≤ lv.d := by
  unfold Level.cap
  cases h : lv.strata with
  | nil => exact Nat.zero_le _
  | cons c cs => exact strataOf_le lv.d _ _ c (by rw [← Level.strata, h]; exact List.mem_cons_self)

omit [Field F] [CharP F 2] [Extension F] in
theorem saltsAt_length (saltBits : ℕ) (sch : List Level) (tape : List Bool) (l : ℕ) :
    (saltsAt saltBits sch tape l).length = 2 ^ (sch.getD l noLevel).d := by simp [saltsAt_eq]

omit [Field F] [CharP F 2] [Extension F] in
theorem saltsAt_bits (saltBits : ℕ) (sch : List Level) (tape : List Bool) (l : ℕ) (hl : l < sch.length)
    (ht : (sch.map fun lv => 2 ^ lv.d * saltBits).sum ≤ tape.length) :
    ∀ t ∈ saltsAt saltBits sch tape l, t.length = saltBits := by
  intro t ht'
  simp only [saltsAt_eq, List.mem_map, List.mem_range] at ht'
  obtain ⟨p, hp, rfl⟩ := ht'
  have hsplit : (sch.map fun lv => 2 ^ lv.d * saltBits).sum =
      ((sch.take l).map fun lv => 2 ^ lv.d * saltBits).sum + 2 ^ sch[l].d * saltBits +
        ((sch.drop (l + 1)).map fun lv => 2 ^ lv.d * saltBits).sum := by
    have hm : l < (sch.map fun lv => 2 ^ lv.d * saltBits).length := by simpa using hl
    conv_lhs => rw [← List.take_append_drop l (sch.map fun lv => 2 ^ lv.d * saltBits), List.sum_append,
      List.drop_eq_getElem_cons hm]
    simp [List.map_take, List.map_drop, add_assoc]
  have hg : sch.getD l noLevel = sch[l] := by simp [List.getD_eq_getElem?_getD, hl]
  rw [hg] at hp
  have : (p + 1) * saltBits ≤ 2 ^ sch[l].d * saltBits := Nat.mul_le_mul_right _ hp
  simp only [List.length_take, List.length_drop]
  rw [Nat.min_eq_left (by rw [add_mul, one_mul] at this; omega)]

omit [CharP F 2] in
theorem rounds_length (split : Bool) (f : Front F) (rs : List (Wide F)) : (f.rounds split rs).2.length = rs.length := by
  induction rs generalizing f with
  | nil => rfl
  | cons r rs ih => rw [Front.rounds_cons]; exact congrArg (· + 1) (ih _)

variable (pack : Word → F) (low : F → ℕ)

omit [CharP F 2] in
/-- **The check's carried coins**: a level adds its lane coins (but level 0's), its samples and its queries. -/
theorem level_carried {Digest : Type} (l : ℕ) (lv : Level) (fd : Fold Digest F) (rounds : List (Wide F)) (a₁ a₂ : List F × F)
    (q : QueryCoins F) (o : Queried Digest) (s : Carried F F) (y₁ y₂ : F × Said F) (hfd : fd.samples = [y₁, y₂]) :
    let r := (level pack low l lv fd ⟨rounds, [a₁, a₂], q⟩ o s).1
    r.levels = (if l = 0 then s.levels else s.levels ++ [rounds]) ∧
      r.samples = s.samples ++ [⟨a₁.1, a₁.2, some l⟩, ⟨a₂.1, a₂.2, some l⟩] ∧
      r.cons = s.cons ++ [⟨lv.cols, positions low lv q.queries, q.alpha, q.batch, l⟩] := by
  simp [level, query, hfd]

end Constructions.FlockTyped
