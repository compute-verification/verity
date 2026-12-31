module

public import Proofs.Constructions.FlockTyped.OpeningSound

/-! The check's state before level l reads the openings only through their rows (`carriedAt_congr`), and where the bit
holds on rows that are the words' those rows are the words' at the queries' positions (`rows_pinned`); so it is a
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
/-- **The state before level k reads** the batched claim, the value, the first message, the levels below k's messages
    and coins, the point, the batch, and the rows of the levels below k. -/
theorem carriedAt_congr (S : Constraints) (b : Batched E E S) (r r' : OpeningResponse Digest E) (c c' : OpeningCoins E)
    (o o' : Openings Digest) (k : Nat) (value : r.value = r'.value) (first : r.first = r'.first)
    (folds : r.folds.take k = r'.folds.take k) (point : c.point = c'.point) (batch : c.batch = c'.batch)
    (cfolds : c.folds.take k = c'.folds.take k)
    (rows : ∀ j < k, (o.getD j ⟨[], [], []⟩).rows = (o'.getD j ⟨[], [], []⟩).rows) :
    carriedAt packing low S b r c o k = carriedAt packing low S b r' c' o' k := by
  unfold carriedAt
  rw [take_zip, take_zip, take_zip, take_zip, folds, cfolds, value, first, point, batch]
  refine List.foldl_ext _ _ _ fun st x hx => ?_
  obtain ⟨j, f, fc⟩ := x
  have hj : j < k := by
    have := (List.of_mem_zip hx).1
    rw [List.take_range] at this
    exact Nat.lt_of_lt_of_le (List.mem_range.mp this) (Nat.min_le_left _ _)
  exact congrArg Prod.fst (level_rows packing low j _ f fc _ _ (rows j hj) st)

theorem foldl_tails_eq {σ α β γ : Type} (f : σ × List β × List γ → α → σ × List β × List γ) (g : α → β) (h : α → γ)
    (step : ∀ acc a, (f acc a).2.1 = acc.2.1 ++ [g a] ∧ (f acc a).2.2 = acc.2.2 ++ [h a]) :
    ∀ (l : List α) (init : σ × List β × List γ),
      (l.foldl f init).2.1 = init.2.1 ++ l.map g ∧ (l.foldl f init).2.2 = init.2.2 ++ l.map h
  | [], _ => by simp
  | a :: l, init => by
    rw [List.foldl_cons, (foldl_tails_eq f g h step l _).1, (foldl_tails_eq f g h step l _).2, (step init a).1,
      (step init a).2]
    simp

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

/-- Every checked level has the scheduled shape, a cap and the positions of its queries. -/
theorem checkFrom_level (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest E)) (last : List (Said E)) (word : List E) (c : OpeningCoins E) (o : Openings Digest)
    (start : Carried E E) (j : Nat) (hj : j < sch.length) (rf : folds.length = sch.length - 1)
    (cf : c.folds.length = sch.length - 1) :
    ∃ cp, (checkFrom ω pack low sch S cap basis folds last word c o start).2.2[j]? =
      some (sch.getD j noLevel, cp, positions low (sch.getD j noLevel)
        (if j < sch.length - 1 then (foldCoinsAt c j).query else c.query).queries) := by
  unfold checkFrom
  dsimp only
  rw [(foldl_tails_eq _ (fun x => x.2.1.cap) (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries)
    (fun acc a => ⟨rfl, rfl⟩) _ _).1, (foldl_tails_eq _ (fun x => x.2.1.cap)
      (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries) (fun acc a => ⟨rfl, rfl⟩) _ _).2]
  have lz : ((List.range (sch.length - 1)).zip (folds.zip c.folds)).length = sch.length - 1 := by simp [rf, cf]
  refine ⟨([cap] ++ ((List.range (sch.length - 1)).zip (folds.zip c.folds)).map fun x => x.2.1.cap)[j]'(by
    simp only [List.length_append, List.length_singleton, List.length_map, lz]; omega), ?_⟩
  rw [List.getElem?_zip_eq_some, List.getElem?_zip_eq_some]
  refine ⟨by simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : j < sch.length)],
    List.getElem?_eq_getElem _, ?_⟩
  rw [List.nil_append]
  split
  · rename_i lt
    have hz : ((List.range (sch.length - 1)).zip (folds.zip c.folds))[j]? =
        some (j, folds.getD j ⟨[], [], [], (0, 0)⟩, foldCoinsAt c j) := by
      simp [foldCoinsAt, List.getD_eq_getElem?_getD, lt, rf, cf]
    rw [List.getElem?_append_left (by simp [lz]; omega), List.getElem?_map, hz]
    rfl
  · have eq : j = sch.length - 1 := by omega
    rw [List.getElem?_append_right (by simp [lz]; omega)]
    simp only [List.length_map, lz, eq, Nat.sub_self, List.getElem?_cons_zero]
    rfl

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

/-- **The rows the bit opens are the words'**: where the check's bit holds on openings whose rows are the words'
    (`RowsOn`), level j's rows below the last are the word's at its queries' positions. -/
theorem rows_pinned [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest) (w₀ : Nat → List Word)
    (ws : Nat → Nat → List Word)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true)
    (rows : RowsOn w₀ ws (entries (levelsOf packing ω low S cap b r c o) o))
    (cf : c.folds.length = lastIndex S.m) (j : Nat) (hj : j < lastIndex S.m) :
    (o.getD j ⟨[], [], []⟩).rows =
      (positions low (levelOf S.m j) (foldCoinsAt c j).query.queries).map (wordAt w₀ ws j) := by
  rw [checkOpening_levels, Bool.and_eq_true, Bool.and_eq_true] at bit
  obtain ⟨⟨sh, op⟩, -⟩ := bit
  obtain ⟨rf, -, -, -⟩ := checkFrom_shapes ω low packing.pack _ _ _ _ _ _ _ _ _ _ sh
  obtain ⟨cp, hl⟩ := checkFrom_level ω low packing.pack (schedule S.m) S cap b.sums r.folds r.last r.word c o _ j (by unfold lastIndex at hj; omega) rf cf
  unfold lastIndex at hj
  simp only [hj, ↓reduceIte] at hl
  exact (opened_rows node leaf saltBits (fun _ lv => 2 ^ lv.lanes) _ o w₀ ws op rows j _ cp _ hl).1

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
