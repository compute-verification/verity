import Proofs.Flock.Soundness.Refine.StmtOf

/-! **The rows a deployed statement's matrices have**, listed: `statementRow` lists a column as many times as
the layout has the cell (`statementRow_count`), so `matA` and `matB` are the lists' counts mod 2. The ranges' part of a
row is read from its slot type's rows, Δ's from a table of its pairs by row. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open FlockLevel3 (covers)
open _root_.Flock (Stmt Sparse LookupTable Kind Range Lookup.word)

/-- Row i of a sparse matrix, inside its width. -/
def sparseRow (m : Sparse) (i : ℕ) : List ℕ := if i < m.rows then (m.row i).toList.filter (· < m.width) else []

/-- The columns a lookup table's product row i reads: the row is bit j of the words at one high part. -/
def lookupRow (lk : LookupTable) (i : ℕ) : List ℕ :=
  let high := 2 ^ (lk.n - lk.lo)
  let j := (i - lk.prod0) / high
  if lk.prod0 ≤ i ∧ j < 32 ∧ j < lk.bits then
    ((List.range (2 ^ lk.lo)).filter fun l =>
      (Lookup.word lk (2 ^ lk.lo) (2 ^ lk.bits - 1) ((i - lk.prod0) % high) l).testBit j).map (lk.loTop + ·)
  else []

/-- A slot type's row i on its A side. -/
def slotRowA (st : Stmt) : Kind → ℕ → List ℕ
  | .comp => sparseRow st.leaf.comp.a
  | .net j => sparseRow (st.c.nets.getD j default).2.a
  | .mask => fun i => [i]

/-- A slot type's row i on its B side, a lookup slot's table rows with it. -/
def slotRowB (st : Stmt) : Kind → ℕ → List ℕ
  | .comp => sparseRow st.leaf.comp.b
  | .net j => fun i =>
    let net := (st.c.nets.getD j default).2
    sparseRow net.b i ++ match net.lookup with
      | some lk => (lookupRow lk i).filter (· < net.b.width)
      | none => []
  | .mask => fun i => [i]

/-- Row i of the ranges' slots: each range's own row in the slot that holds i, at the columns no later range covers. -/
def rangeRow (row : Kind → ℕ → List ℕ) : List Range → ℕ → List ℕ
  | [], _ => []
  | r :: rs, i =>
    let slot := 2 ^ r.slotLog
    (if covers r i then (((row r.kind (i % slot)).filter (· < slot)).map (i / slot * slot + ·)).filter
      fun c => (lastCover rs c).isNone else []) ++ rangeRow row rs i

/-- Δ's pairs (i, c) by row, below n. -/
def deltaRows (n : ℕ) (d : Array (ℕ × ℕ)) : Array (List ℕ) :=
  d.toList.foldl (fun rows ic => rows.modify ic.1 (ic.2 :: ·)) (Array.replicate n [])

theorem card_range (n : ℕ) (p : ℕ → Prop) [DecidablePred p] :
    ((Finset.range n).filter p).card = (List.range n).countP fun x => decide (p x) := by
  rw [List.countP_eq_length_filter]; rfl

theorem count_filter' (l : List ℕ) (p : ℕ → Bool) (c : ℕ) :
    (l.filter p).count c = if p c = true then l.count c else 0 := by
  split
  · next h => exact List.count_filter h
  · next h => exact List.count_eq_zero.mpr fun m => h (List.mem_filter.mp m).2

theorem sparseRow_count (m : Sparse) (i c : ℕ) : (sparseRow m i).count c = spCnt m i c := by
  unfold sparseRow spCnt
  by_cases hi : i < m.rows
  · simp only [hi, ↓reduceIte, true_and, count_filter', decide_eq_true_eq]
    refine if_congr Iff.rfl ?_ rfl
    rw [card_range, Sparse.row, Array.toList_map, Array.toList_range, List.count_eq_countP, List.countP_map]
    have hl : m.len[i]! = m.len.getD i 0 := by rw [Array.getElem!_eq_getD]; rfl
    have hs : m.start[i]! = m.start.getD i 0 := by rw [Array.getElem!_eq_getD]; rfl
    rw [hl]
    refine List.countP_congr fun t _ => ?_
    simp [Sparse.col, hs]
  · simp [hi]

theorem lookupRow_count (lk : LookupTable) (i c : ℕ) : (lookupRow lk i).count c = lkCnt lk i c := by
  have pos : 0 < 2 ^ (lk.n - lk.lo) := Nat.two_pow_pos _
  unfold lookupRow lkCnt
  dsimp only
  set H := 2 ^ (lk.n - lk.lo)
  by_cases hj : lk.prod0 ≤ i ∧ (i - lk.prod0) / H < 32 ∧ (i - lk.prod0) / H < lk.bits
  · rw [ite_eq_left hj, List.count_eq_countP, List.countP_map, List.countP_filter]
    have split : i - lk.prod0 = H * ((i - lk.prod0) / H) + (i - lk.prod0) % H := (Nat.div_add_mod _ _).symm
    have low := Nat.mod_lt (i - lk.prod0) pos
    refine Eq.trans (b := ((Finset.range (2 ^ lk.lo)).filter fun l => lk.loTop + l = c ∧
      (Lookup.word lk (2 ^ lk.lo) (2 ^ lk.bits - 1) ((i - lk.prod0) % H) l).testBit ((i - lk.prod0) / H) = true).card)
      (by rw [card_range]; exact List.countP_congr fun l _ => by simp) ?_
    refine Finset.card_bij' (fun l _ => ((i - lk.prod0) % H, l, (i - lk.prod0) / H)) (fun x _ => x.2.1) ?_ ?_
      (fun _ _ => rfl) ?_
    · intro l hl
      simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_product] at hl ⊢
      exact ⟨⟨low, hl.1, hj.2.1⟩, hl.2.1, hl.2.2, hj.2.2, by rw [Nat.mul_comm _ H]; omega⟩
    all_goals
      rintro ⟨h, l, j⟩ m
      simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_range] at m
      obtain ⟨⟨mh, ml, mj⟩, hc, hb, hbits, hi⟩ := m
      have d : i - lk.prod0 = H * j + h := by rw [Nat.mul_comm]; omega
      have e₁ : (i - lk.prod0) / H = j := by rw [d, Nat.mul_add_div pos, Nat.div_eq_of_lt mh, Nat.add_zero]
      have e₂ : (i - lk.prod0) % H = h := by rw [d, Nat.mul_add_mod, Nat.mod_eq_of_lt mh]
    · simp only [Finset.mem_filter, Finset.mem_range, e₁, e₂]
      exact ⟨ml, hc, hb⟩
    · simp only [e₁, e₂]
  · rw [ite_eq_right hj, List.count_nil]
    symm
    rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    rintro ⟨h, l, j⟩ m ⟨-, -, hb, hi⟩
    simp only [Finset.mem_product, Finset.mem_range] at m
    refine hj ⟨by rw [← hi]; dsimp only; omega, ?_⟩
    have : (i - lk.prod0) / H = j := by
      rw [show i - lk.prod0 = H * j + h by dsimp only at hi; rw [Nat.mul_comm]; omega, Nat.mul_add_div pos, Nat.div_eq_of_lt m.1, Nat.add_zero]
    rw [this]
    exact ⟨m.2.2, hb⟩

theorem slotRowA_count (st : Stmt) (k : Kind) (i c : ℕ) : (slotRowA st k i).count c = slotA st k i c := by
  cases k <;> simp [slotRowA, slotA, sparseRow_count, List.count_singleton]

theorem slotRowB_count (st : Stmt) (k : Kind) (i c : ℕ) : (slotRowB st k i).count c = slotB st k i c := by
  cases k with
  | comp => exact sparseRow_count ..
  | mask => simp [slotRowB, slotB, List.count_singleton]
  | net j =>
    simp only [slotRowB, slotB, List.count_append, sparseRow_count]
    congr 1
    cases (st.c.nets.getD j default).2.lookup with
    | none => rfl
    | some lk => simp only [lkSide, count_filter', lookupRow_count, decide_eq_true_eq]

/-- A slot's row moved to the slot's place counts at the slot's columns only. -/
theorem slot_count (row : List ℕ) {slot : ℕ} (pos : 0 < slot) (q c : ℕ) :
    ((row.filter (· < slot)).map (q * slot + ·)).count c = if q = c / slot then row.count (c % slot) else 0 := by
  split
  · next h =>
    subst h
    have e : c = c / slot * slot + c % slot := by rw [Nat.mul_comm]; exact (Nat.div_add_mod c slot).symm
    generalize c / slot = q at e
    conv_lhs => rw [e]
    rw [List.count_map_of_injective _ _ (fun _ _ h => Nat.add_left_cancel h), count_filter',
      ite_eq_left (by simpa using Nat.mod_lt c pos)]
  · next h =>
    refine List.count_eq_zero.mpr fun m => h ?_
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp m
    have lt : t < slot := by simpa using (List.mem_filter.mp ht).2
    rw [Nat.mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt lt, Nat.add_zero]

theorem rangeRow_count (row : Kind → ℕ → List ℕ) (side : Kind → ℕ → ℕ → ℕ)
    (same : ∀ k i c, (row k i).count c = side k i c) (i c : ℕ) :
    ∀ rs, (rangeRow row rs i).count c = rangeCnt side rs i c
  | [] => rfl
  | r :: rs => by
    have ih := rangeRow_count row side same i c rs
    rw [rangeRow, List.count_append, ih]
    unfold rangeCnt
    rw [lastCover]
    cases h : lastCover rs c with
    | some r' =>
      simp only [Option.some_or, Nat.add_eq_right]
      split
      · simp [count_filter', h]
      · rfl
    | none =>
      simp only [Option.none_or, Nat.add_zero]
      have at_ := slot_count (row r.kind (i % 2 ^ r.slotLog)) (Nat.two_pow_pos r.slotLog) (i / 2 ^ r.slotLog) c
      by_cases e : i / 2 ^ r.slotLog = c / 2 ^ r.slotLog
      · have cov : covers r i ↔ covers r c := by unfold covers; rw [e]
        by_cases hc : covers r c
        · rw [ite_eq_left (cov.mpr hc), count_filter', h, ite_eq_left (show (none : Option Range).isNone = true from rfl), at_, ite_eq_left e, same]
          simp [hc, e]
        · simp [cov, hc]
      · rw [ite_eq_right e] at at_
        split <;> split <;> simp_all

theorem deltaRows_count (n : ℕ) (d : Array (ℕ × ℕ)) (i c : ℕ) (hi : i < n) :
    ((deltaRows n d).getD i []).count c = dCnt d i c := by
  have go : ∀ (l : List (ℕ × ℕ)) (rows : Array (List ℕ)), i < rows.size →
      ((l.foldl (fun rows ic => rows.modify ic.1 (ic.2 :: ·)) rows).getD i []).count c =
        (rows.getD i []).count c + l.count (i, c) := by
    intro l
    induction l with
    | nil => intro rows _; rfl
    | cons ic l ih =>
      intro rows hr
      rw [List.foldl_cons, ih _ (by simpa using hr)]
      have here : (rows.modify ic.1 (ic.2 :: ·)).getD i [] = if ic.1 = i then ic.2 :: rows.getD i [] else rows.getD i [] := by
        simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify]
        split <;> simp [Array.getElem?_eq_getElem hr]
      obtain ⟨a, b⟩ := ic
      rw [here]
      by_cases ha : a = i
      · by_cases hb : b = c
        · simp [ha, hb]; omega
        · simp [ha, hb]
      · simp [ha]
  rw [deltaRows, go _ _ (by simpa using hi)]
  simp [Array.getD_eq_getD_getElem?, hi, dCnt]

/-- The columns below 2^kLog, as a block's. -/
def inBlock (kLog : ℕ) (row : List ℕ) : List (Fin (2 ^ kLog)) :=
  row.filterMap fun c => if h : c < 2 ^ kLog then some ⟨c, h⟩ else none

theorem inBlock_count {kLog : ℕ} (c : Fin (2 ^ kLog)) : ∀ row : List ℕ, (inBlock kLog row).count c = row.count c.val
  | [] => rfl
  | d :: row => by
    have ih := inBlock_count c row
    unfold inBlock at ih ⊢
    by_cases h : d < 2 ^ kLog
    · rw [List.filterMap_cons_some (dite_eq_left h), List.count_cons, List.count_cons, ih]
      simp [Fin.ext_iff]
    · rw [List.filterMap_cons_none (dite_eq_right h), ih, List.count_cons_of_ne (by have := c.isLt; omega)]

/-- **A deployed statement's row** on one side, whose slot types' rows are `row` and whose Δ's pairs are `delta` by row. -/
def statementRow (st : Stmt) (row : Kind → ℕ → List ℕ) (delta : Array (List ℕ)) (i : Fin (2 ^ st.c.kLog)) :
    List (Fin (2 ^ st.c.kLog)) :=
  inBlock st.c.kLog (rangeRow row st.c.ranges.toList i ++ delta.getD i [])

theorem statementRow_count (st : Stmt) (row : Kind → ℕ → List ℕ) (side : Kind → ℕ → ℕ → ℕ)
    (same : ∀ k i c, (row k i).count c = side k i c) (d : Array (ℕ × ℕ)) (i c : Fin (2 ^ st.c.kLog)) :
    (statementRow st row (deltaRows (2 ^ st.c.kLog) d) i).count c =
      rangeCnt side st.c.ranges.toList i c + dCnt d i c := by
  rw [statementRow, inBlock_count, List.count_append, rangeRow_count row side same, deltaRows_count _ _ _ _ i.isLt]

end Constructions.FlockTyped.Deployed
