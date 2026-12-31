module

public import Proofs.Constructions.FlockTyped.OpeningQueryWeight
public import Proofs.Constructions.FlockTyped.OpeningLevels
import Proofs.Constructions.FlockTyped.OpeningCarried

/-! The rows an accepted opening opens: each level the check reads at its schedule level and its queries' positions
(`levelsOf_getElem`), so where the check's bit holds and the rows are the words' (`RowsOn`), level l's rows are its
word at its queries' positions, each of its lanes (`rows_words`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F] (packing : Packing F) (ω : ℕ → F) (low : F → ℕ)
  {Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ)

/-- Level l's query coins: a fold's below the last, the last level's at it. -/
def levelQuery (S : Constraints) (c : OpeningCoins F) (l : ℕ) : QueryCoins F :=
  if l < lastIndex S.m then (foldCoinsAt c l).query else c.query

omit [CharP F 2] [DecidableEq Digest] in
/-- **The levels the check reads**: level l, at most the last, at its schedule level and its queries' positions. -/
theorem levelsOf_getElem (S : Constraints) (cap : List Digest) (b : Batched F F S) (r : OpeningResponse Digest F)
    (c : OpeningCoins F) (o : Openings Digest) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (hr : r.folds.length = lastIndex S.m)
    (hc : c.folds.length = lastIndex S.m) (l : ℕ) (hl : l ≤ lastIndex S.m) :
    ∃ cp : List Digest, (levelsOf packing ω low S cap b r c o)[l]? =
      some (levelOf S.m l, cp, positions low (levelOf S.m l) (levelQuery S c l).queries) := by
  have hsl : (schedule S.m).length = lastIndex S.m + 1 := by
    have := (schedule_shape S.m h1 h2).1; simp only [lastIndex, schedule, List.length_map, List.length_range]; omega
  have atLevel := checkFrom_level ω low packing.pack (schedule S.m) S cap b.sums r.folds r.last r.word c o
    (begin b.total r.value r.first c.point c.batch) l (by omega) hr hc
  exact atLevel

omit [CharP F 2] in
/-- The check's bit holds only on messages of the schedule's many levels. -/
theorem bit_folds (S : Constraints) (cap : List Digest) (b : Batched F F S) (r : OpeningResponse Digest F)
    (c : OpeningCoins F) (o : Openings Digest)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true) :
    r.folds.length = lastIndex S.m := by
  rw [checkOpening_eq] at bit
  simp only [checkRest, Bool.and_eq_true, beq_iff_eq] at bit
  exact bit.1.1.1.1.1.1.1.1

omit [CharP F 2] in
/-- **Level l's rows are its word's**: where the check's bit holds on messages and coins of the schedule's many levels
    and the opened rows are the words' (`RowsOn`), level l's rows are its word at its queries' positions, and the word
    has the level's lanes at each of them. -/
theorem rows_words (S : Constraints) (cap : List Digest) (b : Batched F F S) (r : OpeningResponse Digest F)
    (c : OpeningCoins F) (o : Openings Digest) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (hc : c.folds.length = lastIndex S.m)
    (w₀ : ℕ → List Word) (ws : ℕ → ℕ → List Word)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true)
    (rows : RowsOn w₀ ws (entries (levelsOf packing ω low S cap b r c o) o)) (l : ℕ) (hl : l ≤ lastIndex S.m) :
    let pos := positions low (levelOf S.m l) (levelQuery S c l).queries
    (o.getD l ⟨[], [], []⟩).rows = pos.map (wordAt w₀ ws l) ∧
      ∀ p ∈ pos, (wordAt w₀ ws l p).length = 2 ^ (levelOf S.m l).lanes := by
  intro pos
  have bit' := bit
  rw [checkOpening_levels, Bool.and_eq_true, Bool.and_eq_true] at bit'
  have hr := bit_folds packing ω low node leaf saltBits S cap b r c o bit
  obtain ⟨cp, hget⟩ := levelsOf_getElem packing ω low S cap b r c o h1 h2 hr hc l hl
  exact opened_rows node leaf saltBits (fun _ lv => 2 ^ lv.lanes) _ o w₀ ws bit'.1.2 rows l _ cp _ hget

end Constructions.FlockTyped
