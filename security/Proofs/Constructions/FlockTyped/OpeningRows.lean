module

public import Proofs.Constructions.FlockTyped.OpeningQueryWeight
public import Proofs.Constructions.FlockTyped.OpeningLevels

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
theorem chStep_lists (sch : List Level) (o : Openings Digest) :
    ∀ (xs : List (ℕ × Fold Digest F × FoldCoins F)) (st : Carried F F × List (List Digest) × List (List ℕ)),
      (xs.foldl (chStep low packing.pack sch o) st).2.1 = st.2.1 ++ xs.map (fun p => p.2.1.cap) ∧
        (xs.foldl (chStep low packing.pack sch o) st).2.2 =
          st.2.2 ++ xs.map fun p => positions low (sch.getD p.1 noLevel) p.2.2.query.queries
  | [], _ => by simp
  | ⟨l, f, fc⟩ :: xs, st => by
    obtain ⟨h1, h2⟩ := chStep_lists sch o xs (chStep low packing.pack sch o st (l, f, fc))
    refine ⟨h1.trans ?_, h2.trans ?_⟩ <;> simp [chStep, level, query]

omit [CharP F 2] [DecidableEq Digest] in
/-- **The levels the check reads**: level l, at most the last, at its schedule level and its queries' positions. -/
theorem levelsOf_getElem (S : Constraints) (cap : List Digest) (b : Batched F F S) (r : OpeningResponse Digest F)
    (c : OpeningCoins F) (o : Openings Digest) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (hr : r.folds.length = lastIndex S.m)
    (hc : c.folds.length = lastIndex S.m) (l : ℕ) (hl : l ≤ lastIndex S.m) :
    ∃ cp : List Digest, (levelsOf packing ω low S cap b r c o)[l]? =
      some (levelOf S.m l, cp, positions low (levelOf S.m l) (levelQuery S c l).queries) := by
  have hsl : (schedule S.m).length = lastIndex S.m + 1 := by
    have := (schedule_shape S.m h1 h2).1; simp only [lastIndex, schedule, List.length_map, List.length_range]; omega
  let st0 : Carried F F × List (List Digest) × List (List ℕ) := (begin b.total r.value r.first c.point c.batch, [cap], [])
  let ys := (List.range (lastIndex S.m)).map fun l => (l, foldMessagesAt r l, foldCoinsAt c l)
  have hL : levelsOf packing ω low S cap b r c o = (schedule S.m).zip
      ((ys.foldl (chStep low packing.pack (schedule S.m) o) st0).2.1.zip
        ((ys.foldl (chStep low packing.pack (schedule S.m) o) st0).2.2 ++
          [positions low (levelOf S.m (lastIndex S.m)) c.query.queries])) := by
    simp only [ys, ← zip_levels (lastIndex S.m) r c hr hc]; rfl
  obtain ⟨hcaps, hpos⟩ := chStep_lists packing low (schedule S.m) o ys st0
  simp only [st0, ys, List.nil_append, List.map_map] at hcaps hpos
  obtain ⟨cp, hcp⟩ : ∃ cp, ((ys.foldl (chStep low packing.pack (schedule S.m) o) st0).2.1)[l]? = some cp :=
    ⟨_, List.getElem?_eq_getElem (by simp only [ys, st0, hcaps]; simp; omega)⟩
  refine ⟨cp, ?_⟩
  rw [hL, List.getElem?_zip_eq_some]
  refine ⟨?_, List.getElem?_zip_eq_some.mpr ⟨hcp, ?_⟩⟩
  · simp [levelOf, List.getD_eq_getElem?_getD, show l < (schedule S.m).length by omega]
  · simp only [ys, st0] at hpos ⊢
    rw [hpos]
    rcases Nat.lt_or_ge l (lastIndex S.m) with h | h
    · rw [List.getElem?_append_left (by simpa using h)]
      simp [levelQuery, h, levelOf]
    · have hle : l = lastIndex S.m := by omega
      subst hle
      rw [List.getElem?_append_right (by simp)]
      simp [levelQuery]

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
  set levels := levelsOf packing ω low S cap b r c o
  have hmem : ((levelOf S.m l, cp, pos), l) ∈ levels.zipIdx :=
    List.mem_of_getElem? (i := l) (by rw [List.getElem?_zipIdx, hget]; simp [pos])
  have hp := List.all_eq_true.mp bit'.1.2 _ hmem
  simp only [pathsAt, Bool.and_eq_true, beq_iff_eq] at hp
  obtain ⟨⟨⟨⟨-, hrl⟩, hsl⟩, hpl⟩, hall⟩ := hp
  set q := o.getD l ⟨[], [], []⟩
  have hzl : (pos.zip (q.rows.zip (q.salts.zip q.paths))).length = pos.length := by simp [hrl, hsl, hpl]
  have at_j : ∀ j (hj : j < pos.length), q.rows[j]'(by omega) = wordAt w₀ ws l pos[j] ∧
      (q.rows[j]'(by omega)).length = 2 ^ (levelOf S.m l).lanes := by
    intro j hj
    have hz := List.getElem_mem (l := pos.zip (q.rows.zip (q.salts.zip q.paths))) (n := j) (by omega)
    simp only [List.getElem_zip] at hz
    have ho := List.all_eq_true.mp hall _ hz
    simp only [opens, Bool.and_eq_true, beq_iff_eq] at ho
    refine ⟨?_, ho.1.1.1⟩
    have he := rows ⟨l, levelOf S.m l, cp, pos[j], q.rows[j]'(by omega), q.salts[j]'(by omega),
      q.paths[j]'(by omega)⟩ (List.mem_flatMap.mpr ⟨_, hmem, List.mem_map.mpr ⟨_, hz, rfl⟩⟩)
    simp only at he
    rw [he, wordAt]; split <;> rfl
  refine ⟨List.ext_getElem (by simp [hrl]) fun j h₁ h₂ => ?_, fun p hp => ?_⟩
  · rw [List.getElem_map]; exact (at_j j (by simpa using h₂)).1
  · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hp
    rw [← (at_j j hj).1]; exact (at_j j hj).2

end Constructions.FlockTyped
