module

public import Proofs.Constructions.FlockTyped.OpeningLayout
public import Proofs.Constructions.FlockTyped.OpeningSchedule
public import Proofs.Constructions.FlockTyped.OpeningSound

/-! The check's state before level l reads the openings only through their rows (`carriedAt_congr`), and where the bit
holds on rows that are the words' those rows are the words' at the queries' positions (`checked_rows_iff`); so it is a
function of the words, the messages and the coins before level l's lanes. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (packing : Packing E) (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)

omit [Inv E] in
/-- A level's step reads its openings only through their rows. -/
theorem level_rows (l : Nat) (lv : Level) (f : Fold Digest E) (fc : FoldCoins E) (o o' : Queried Digest)
    (rows : o.rows = o'.rows) (st : Carried E E) :
    level packing.pack low l lv f fc o st = level packing.pack low l lv f fc o' st := by
  simp only [level, query, rows]

omit [Inv E] in
/-- A level's step's positions are its queries'. -/
theorem level_positions (l : Nat) (lv : Level) (f : Fold Digest E) (fc : FoldCoins E) (o : Queried Digest)
    (st : Carried E E) : (level packing.pack low l lv f fc o st).2 = positions low lv fc.query.queries := rfl

theorem take_zip {α β : Type} (a : List α) (b : List β) (k : Nat) : (a.zip b).take k = (a.take k).zip (b.take k) :=
  List.take_zipWith

omit [Inv E] in
/-- With an arbitrary initial claim, only earlier folds and opened
rows affect the state. Salts and authentication paths may vary. -/
theorem beforeLevel_congr (sch : List Level) (initial : Wide E × Said E)
    (r r' : OpeningResponse Digest E) (c c' : OpeningCoins E)
    (o o' : Openings Digest) (k : Nat)
    (folds : r.folds.take k = r'.folds.take k) (point : c.point = c'.point) (batch : c.batch = c'.batch)
    (cfolds : c.folds.take k = c'.folds.take k)
    (rows : ∀ j < k, (o.getD j ⟨[], [], []⟩).rows = (o'.getD j ⟨[], [], []⟩).rows) :
    beforeLevel packing low sch initial r c o k = beforeLevel packing low sch initial r' c' o' k := by
  unfold beforeLevel
  rw [take_zip, take_zip, take_zip, take_zip, folds, cfolds, point, batch]
  refine List.foldl_ext _ _ _ fun st x hx => ?_
  obtain ⟨j, f, fc⟩ := x
  have hj : j < k := by
    have := (List.of_mem_zip hx).1
    rw [List.take_range] at this
    exact Nat.lt_of_lt_of_le (List.mem_range.mp this) (Nat.min_le_left _ _)
  exact congrArg Prod.fst (level_rows packing low j _ f fc _ _ (rows j hj) st)

omit [Inv E] in
/-- **The state before level k reads** the batched claim, the value, the first message, the levels below k's messages
    and coins, the point, the batch, and the rows of the levels below k. -/
theorem carriedAt_congr (S : Constraints) (b : Batched E E S) (r r' : OpeningResponse Digest E) (c c' : OpeningCoins E)
    (o o' : Openings Digest) (k : Nat) (value : r.value = r'.value) (first : r.first = r'.first)
    (folds : r.folds.take k = r'.folds.take k) (point : c.point = c'.point) (batch : c.batch = c'.batch)
    (cfolds : c.folds.take k = c'.folds.take k)
    (rows : ∀ j < k, (o.getD j ⟨[], [], []⟩).rows = (o'.getD j ⟨[], [], []⟩).rows) :
    carriedAt packing low S b r c o k = carriedAt packing low S b r' c' o' k := by
  unfold carriedAt
  rw [value, first, point, batch]
  exact beforeLevel_congr packing low _ _ r r' c c' o o' k folds point batch cfolds rows

/-- Where a fold rule holds of a list's entries from index i on, it holds of each entry there. -/
theorem all_zipIdx_drop {α : Type} (xs : List α) (P : α → Nat → Bool) (i : Nat)
    (h : ((xs.zipIdx.drop i).all fun (x, l) => P x l) = true) (l : Nat) (hi : i ≤ l) (hl : l < xs.length) :
    P xs[l] l = true := by
  have mem : (xs[l], l) ∈ xs.zipIdx.drop i := List.mem_iff_getElem.mpr
    ⟨l - i, by simp; omega, by simp [List.getElem_zipIdx, Nat.add_sub_cancel' hi]⟩
  exact List.all_eq_true.mp h _ mem

section check
variable (pack : Word → E)

/-- **The check's lists have the schedule's lengths** where its bit holds. -/
theorem checkFrom_shapes (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest E)) (last : List (Said E)) (word : List E) (c : OpeningCoins E) (o : Openings Digest)
    (start : Carried E E) (h : (checkFrom ω pack low sch S cap basis folds last word c o start).2.1 = true) :
    folds.length = sch.length - 1 ∧ c.folds.length = sch.length - 1 ∧ o.length = sch.length - 1 + 1 ∧
      last.length = 4 := by
  unfold checkFrom at h
  dsimp only at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.1.1.1.1, h.1.1.1.1.1.2, h.1.1.1.1.2, h.1.1.1.2⟩

/-- **The check's folds from level 1 send their levels' lane messages** where its bit holds. -/
theorem checkFrom_sends (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest E)) (last : List (Said E)) (word : List E) (c : OpeningCoins E) (o : Openings Digest)
    (start : Carried E E) (h : (checkFrom ω pack low sch S cap basis folds last word c o start).2.1 = true)
    (l : Nat) (hl0 : 1 ≤ l) (hl : l < folds.length) : folds[l].rounds.length = (sch.getD l noLevel).lanes := by
  unfold checkFrom at h
  dsimp only at h
  simp only [Bool.and_eq_true] at h
  simpa [Fold.Sends] using all_zipIdx_drop folds (fun f l => f.Sends sch l) 1 h.2 l hl0 hl

omit [Add E] [Mul E] [Inv E] [OfNat E 1] [Extension E] in
theorem query_at (c : OpeningCoins E) (n j : Nat) (cf : c.folds.length = n) :
    (c.folds.map (·.query)).getD j c.query = if j < n then (foldCoinsAt c j).query else c.query := by
  by_cases h : j < c.folds.length <;> simp [foldCoinsAt,List.getD_eq_getElem?_getD,← cf,h]

omit [Add E] [Mul E] [Inv E] [OfNat E 1] [Extension E] in
/-- At each level the verifier authenticates the ideal query under the initial cap
or the cap sent by the preceding fold. -/
theorem checked_level (sch : List Level) (cap : List Digest)
    (folds : List (Fold Digest E)) (c : OpeningCoins E)
    (j : Nat) (hj : j < sch.length) (rf : folds.length = sch.length - 1)
    (cf : c.folds.length = sch.length - 1) :
    (checkedLevels low sch cap (folds.map (·.cap)) c)[j]? =
      some (sch.getD j noLevel, (cap :: folds.map (·.cap)).getD j [], positions low (sch.getD j noLevel)
        (if j < sch.length - 1 then (foldCoinsAt c j).query else c.query).queries) := by
  have pos : 0 < sch.length := by omega
  have hc : j < (cap :: folds.map (·.cap)).length := by simp [rf]; omega
  rw [IOP.checked_requests low sch cap folds c pos rf cf, IOP.requests_by_level low sch c pos cf,
    ← query_at c _ j cf]
  rw [List.getElem?_eq_getElem (by simp [hj, rf]; omega)]
  simp [List.getD_eq_getElem?_getD, hj, List.getElem?_eq_getElem hc]

omit [Add E] [Mul E] [Inv E] [OfNat E 1] [Extension E] in
/-- Every parsed entry is at an actual query position. The path need not verify. -/
theorem checked_position (sch : List Level) (cap : List Digest)
    (folds : List (Fold Digest E)) (c : OpeningCoins E) (o : Openings Digest)
    (rf : folds.length = sch.length - 1) (cf : c.folds.length = sch.length - 1)
    {e : Entry Digest} (he : e ∈ entries (checkedLevels low sch cap (folds.map (·.cap)) c) o) :
    let q := if e.level < sch.length - 1 then (foldCoinsAt c e.level).query else c.query
    e.pos ∈ positions low (sch.getD e.level noLevel) q.queries := by
  obtain ⟨pos, atPos, mem⟩ := mem_entries_pos he
  have lt := (checked_entry low sch cap _ c o he).1
  have level := checked_level low sch cap folds c e.level lt rf cf
  have eq := Option.some.inj (atPos.symm.trans level)
  rw [(Prod.mk.inj (Prod.mk.inj eq).2).2] at mem
  exact mem

/-- The rows of an authenticated level are its extracted words in
query order, including repeated positions. The width is supplied
by the verifier, so the result includes the extra masked lanes. -/
theorem opened_rows [DecidableEq Digest] (width : Nat → Level → Nat)
    (levels : List (Level × List Digest × List Nat)) (o : Openings Digest)
    (w₀ : Nat → List Word) (ws : Nat → Nat → List Word)
    (ok : opened node leaf saltBits width levels o = true)
    (rows : RowsOn w₀ ws (entries levels o)) (l : Nat) (lv : Level)
    (cp : List Digest) (pos : List Nat) (atLevel : levels[l]? = some (lv, cp, pos)) :
    (o.getD l ⟨[], [], []⟩).rows = pos.map (wordAt w₀ ws l) ∧
      ∀ p ∈ pos, (wordAt w₀ ws l p).length = width l lv := by
  have hmem : ((lv, cp, pos), l) ∈ levels.zipIdx := List.mem_zipIdx_iff_getElem?.mpr atLevel
  have hp := List.all_eq_true.mp ok _ hmem
  simp only [pathsAt, Bool.and_eq_true, beq_iff_eq] at hp
  obtain ⟨⟨⟨⟨-, hrl⟩, hsl⟩, hpl⟩, hall⟩ := hp
  set q := o.getD l ⟨[], [], []⟩
  have hzl : (pos.zip (q.rows.zip (q.salts.zip q.paths))).length = pos.length := by simp [hrl, hsl, hpl]
  have at_j : ∀ j (hj : j < pos.length), q.rows[j]'(by omega) = wordAt w₀ ws l pos[j] ∧
      (q.rows[j]'(by omega)).length = width l lv := by
    intro j hj
    have hz := List.getElem_mem (l := pos.zip (q.rows.zip (q.salts.zip q.paths))) (n := j) (by omega)
    simp only [List.getElem_zip] at hz
    have ho := List.all_eq_true.mp hall _ hz
    simp only [opens, Bool.and_eq_true, beq_iff_eq] at ho
    refine ⟨?_, ho.1.1.1⟩
    have he := rows ⟨l, lv, cp, pos[j], q.rows[j]'(by omega), q.salts[j]'(by omega),
      q.paths[j]'(by omega)⟩ (List.mem_flatMap.mpr ⟨_, hmem, List.mem_map.mpr ⟨_, hz, rfl⟩⟩)
    simp only at he
    rw [he, wordAt]; split <;> rfl
  refine ⟨List.ext_getElem (by simp [hrl]) fun j h₁ h₂ => ?_, fun p hp => ?_⟩
  · rw [List.getElem_map]; exact (at_j j (by simpa using h₂)).1
  · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hp
    rw [← (at_j j hj).1]; exact (at_j j hj).2

omit [Add E] [Mul E] [Inv E] [OfNat E 1] [Extension E] in
/-- For an authenticated opening, agreement entry by entry is equivalent to
reading the words at the verifier's addresses, in order and with multiplicity.
The verifier supplies the width, including any extra lanes at level zero. -/
theorem checked_rows_iff [DecidableEq Digest] (sch : List Level) (cap : List Digest)
    (folds : List (Fold Digest E)) (c : OpeningCoins E) (o : Openings Digest)
    (width : Nat → Level → Nat) (w₀ : Nat → List Word) (ws : Nat → Nat → List Word)
    (rf : folds.length = sch.length - 1) (cf : c.folds.length = sch.length - 1)
    (ok : opened node leaf saltBits width (checkedLevels low sch cap (folds.map (·.cap)) c) o = true) :
    RowsOn w₀ ws (entries (checkedLevels low sch cap (folds.map (·.cap)) c) o) ↔
      ∀ l < sch.length,
        let lv := sch.getD l noLevel
        let q := if l < sch.length - 1 then (foldCoinsAt c l).query else c.query
        let pos := positions low lv q.queries
        (o.getD l ⟨[], [], []⟩).rows = pos.map (wordAt w₀ ws l) ∧
          ∀ p ∈ pos, (wordAt w₀ ws l p).length = width l lv := by
  constructor
  · intro rows l hl
    have h := checked_level low sch cap folds c l hl rf cf
    exact opened_rows node leaf saltBits width _ o w₀ ws ok rows l _ _ _ h
  intro reads e he
  have lt := (checked_entry low sch cap (folds.map (·.cap)) c o he).1
  obtain ⟨⟨⟨lv, cp, pos⟩, l⟩, mem, rest⟩ := List.mem_flatMap.mp he
  obtain ⟨⟨p, row, salt, path⟩, hit, rfl⟩ := List.mem_map.mp rest
  change l < sch.length at lt
  have atLevel := checked_level low sch cap folds c l lt rf cf
  have same := Option.some.inj ((List.mem_zipIdx_iff_getElem?.mp mem).symm.trans atLevel)
  have rows : (o.getD l ⟨[], [], []⟩).rows = pos.map (wordAt w₀ ws l) := by
    rw [(Prod.mk.inj (Prod.mk.inj same).2).2]
    exact (reads l lt).1
  obtain ⟨i, hi, eq⟩ := List.mem_iff_getElem.mp hit
  simp only [List.getElem_zip, Prod.mk.injEq] at eq
  suffices row = wordAt w₀ ws l p by
    dsimp only
    rw [this, wordAt]
    split <;> rfl
  rw [← eq.2.1, ← eq.1]
  simp only [List.getElem_map, rows]

/-- The opening verifier checks both fold counts before any table can be used. -/
theorem opening_layout [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true) :
    r.folds.length = lastIndex S.m ∧ c.folds.length = lastIndex S.m ∧
    opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes)
      (checkedLevels low (schedule S.m) cap (r.folds.map (·.cap)) c) o = true := by
  rw [checkOpening_levels, Bool.and_eq_true, Bool.and_eq_true] at bit
  obtain ⟨⟨sh, paths⟩, -⟩ := bit
  obtain ⟨rf, cf, -, -⟩ := checkFrom_shapes ω low packing.pack _ _ _ _ _ _ _ _ _ _ sh
  rw [levelsOf, checkFrom_levels] at paths
  exact ⟨rf, cf, paths⟩

def levelQuery (S : Constraints) (c : OpeningCoins E) (l : Nat) : QueryCoins E :=
  if l < lastIndex S.m then (foldCoinsAt c l).query else c.query

theorem rows_words [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest)
    (w₀ : Nat → List Word) (ws : Nat → Nat → List Word)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true)
    (rows : RowsOn w₀ ws (entries (levelsOf packing ω low S cap b r c o) o)) (l : Nat) (hl : l ≤ lastIndex S.m) :
    let pos := positions low (levelOf S.m l) (levelQuery S c l).queries
    (o.getD l ⟨[], [], []⟩).rows = pos.map (wordAt w₀ ws l) ∧
      ∀ p ∈ pos, (wordAt w₀ ws l p).length = 2 ^ (levelOf S.m l).lanes := by
  obtain ⟨rf, cf, paths⟩ := opening_layout packing ω node leaf saltBits low S cap b r c o bit
  rw [levelsOf, checkFrom_levels] at rows
  have len : 3 ≤ (schedule S.m).length := by rw [length_schedule]; exact levelsAt_ge _
  unfold lastIndex at hl
  exact (checked_rows_iff node leaf saltBits low _ _ _ _ _ _ _ _ rf cf paths).mp rows l (by omega)

/-- **An accepted opening's folds send their levels' lane messages**, level 0's among them. -/
theorem checkOpening_sends [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true) (l : Nat)
    (hl : l < r.folds.length) : r.folds[l].rounds.length = (levelOf S.m l).lanes := by
  rw [checkOpening_levels, Bool.and_eq_true, Bool.and_eq_true] at bit
  rcases Nat.eq_zero_or_pos l with rfl | hl0
  · have mem : (r.folds[0], 0) ∈ r.folds.zipIdx.take 1 :=
      List.mem_iff_getElem.mpr ⟨0, by simp; omega, by simp [List.getElem_zipIdx]⟩
    simpa [Fold.Sends, levelOf] using List.all_eq_true.mp bit.2 _ mem
  · exact checkFrom_sends ω low packing.pack _ _ _ _ _ _ _ _ _ _ bit.1.1 l hl0 hl

end check

end Constructions.FlockTyped
