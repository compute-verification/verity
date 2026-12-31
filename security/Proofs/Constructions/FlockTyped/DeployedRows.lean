module

public import Proofs.Flock.Soundness.Refine.StmtOf

/-! **The rows a deployed statement's matrices have**, listed: `statementRow` lists a column as many times as
the layout has the cell (`statementRow_count`), so `matA` and `matB` are the lists' counts mod 2. The ranges' part of a
row is read from its slot type's rows, built once a range, Δ's from a table of its pairs by row. -/

@[expose] public section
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

/-- A range's slots, built once and read by every row in them: its columns run from `start` to `stop`, its slot type's
rows are `rows`, inside a slot of `size` columns, and `later` are the later ranges that meet it. -/
structure Slots where (start stop size : ℕ) (rows : Array (List ℕ)) (later : List Range)

/-- Two ranges have a column in common only if they meet. -/
def meets (r s : Range) : Bool :=
  decide (s.pos0 * 2 ^ s.slotLog < (r.pos0 + r.count) * 2 ^ r.slotLog ∧
    r.pos0 * 2 ^ r.slotLog < (s.pos0 + s.count) * 2 ^ s.slotLog)

/-- Every range's slots, in order, on the side whose slot types' rows are `row`. -/
def slotsOf (row : Kind → ℕ → List ℕ) : List Range → List Slots
  | [] => []
  | r :: rs =>
    let size := 2 ^ r.slotLog
    ⟨r.pos0 * size, (r.pos0 + r.count) * size, size,
      (Array.range size).map fun i => (row r.kind i).filter (· < size), rs.filter (meets r)⟩ :: slotsOf row rs

/-- The columns of `row` moved up by `base`, those below N, before `rest`; n is N, computed once. -/
def place {N : ℕ} (n : {n // n = N}) (base : ℕ) : List ℕ → List (Fin N) → List (Fin N)
  | [], rest => rest
  | c :: row, rest => if h : base + c < n.val then ⟨base + c, n.property ▸ h⟩ :: place n base row rest else place n base row rest

/-- Row i's cells in a range's slots, before `rest`: its slot type's row in the slot that holds i, at the columns no later
range covers. -/
def Slots.cells (s : Slots) {N : ℕ} (n : {n // n = N}) (i : ℕ) (rest : List (Fin N)) : List (Fin N) :=
  if s.start ≤ i ∧ i < s.stop then
    let base := i / s.size * s.size
    let row := s.rows.getD (i % s.size) []
    place n base (if s.later.isEmpty then row else row.filter fun c => (lastCover s.later (base + c)).isNone) rest
  else rest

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

theorem place_count {N : ℕ} (n : {n // n = N}) (base : ℕ) (c : Fin N) : ∀ (row : List ℕ) (rest : List (Fin N)),
    (place n base row rest).count c = (row.map (base + ·)).count c.val + rest.count c
  | [], rest => by simp [place]
  | d :: row, rest => by
    have ih := place_count n base c row rest
    unfold place
    split
    · rw [List.count_cons, ih, List.map_cons, List.count_cons]
      simp only [beq_iff_eq, Fin.ext_iff]
      omega
    · next h =>
      rw [ih, List.map_cons, List.count_cons_of_ne (by have := c.isLt; have := n.property; omega)]

theorem lastCover_none : ∀ (rs : List Range) (c : ℕ), lastCover rs c = none ↔ ∀ r ∈ rs, ¬ covers r c
  | [], _ => by simp [lastCover]
  | r :: rs, c => by
    rw [lastCover, Option.or_eq_none_iff, lastCover_none rs c]
    simp [and_comm]

theorem covers_iff (r : Range) (c : ℕ) :
    covers r c ↔ r.pos0 * 2 ^ r.slotLog ≤ c ∧ c < (r.pos0 + r.count) * 2 ^ r.slotLog := by
  unfold covers
  rw [Nat.le_div_iff_mul_le (Nat.two_pow_pos _), Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]

/-- At a column r covers, only the ranges that meet r can cover it. -/
theorem lastCover_meets (r : Range) (rs : List Range) (c : ℕ) (hc : covers r c) :
    (lastCover (rs.filter (meets r)) c).isNone = (lastCover rs c).isNone := by
  rw [Bool.eq_iff_iff, Option.isNone_iff_eq_none, Option.isNone_iff_eq_none, lastCover_none, lastCover_none]
  refine ⟨fun h s hs cov => h s (List.mem_filter.mpr ⟨hs, ?_⟩) cov, fun h s hs => h s (List.mem_filter.mp hs).1⟩
  rw [covers_iff] at hc cov
  exact decide_eq_true ⟨by omega, by omega⟩

theorem slots_count (row : Kind → ℕ → List ℕ) (side : Kind → ℕ → ℕ → ℕ)
    (same : ∀ k i c, (row k i).count c = side k i c) {N : ℕ} (n : {n // n = N}) (i : ℕ) (c : Fin N) (rest : List (Fin N)) :
    ∀ rs, ((slotsOf row rs).foldr (fun s => s.cells n i) rest).count c = rangeCnt side rs i c + rest.count c
  | [] => (Nat.zero_add _).symm
  | r :: rs => by
    have ih := slots_count row side same n i c rest rs
    have pos := Nat.two_pow_pos r.slotLog
    rw [slotsOf, List.foldr_cons]
    generalize (slotsOf row rs).foldr (fun s => s.cells n i) rest = tail at ih ⊢
    -- the slot's cells are the later ranges' leavings of the slot type's row
    have cells : (Slots.cells ⟨r.pos0 * 2 ^ r.slotLog, (r.pos0 + r.count) * 2 ^ r.slotLog, 2 ^ r.slotLog,
        (Array.range (2 ^ r.slotLog)).map fun i => (row r.kind i).filter (· < 2 ^ r.slotLog), rs.filter (meets r)⟩ n i
          tail).count c = (if covers r i ∧ i / 2 ^ r.slotLog = c.val / 2 ^ r.slotLog ∧ (lastCover rs c.val).isNone then
            side r.kind (i % 2 ^ r.slotLog) (c.val % 2 ^ r.slotLog) else 0) + tail.count c := by
      unfold Slots.cells
      simp only [← covers_iff]
      by_cases hi : covers r i
      · rw [ite_eq_left hi, place_count]
        congr 1
        have read : ((Array.range (2 ^ r.slotLog)).map fun i => (row r.kind i).filter (· < 2 ^ r.slotLog)).getD
            (i % 2 ^ r.slotLog) [] = (row r.kind (i % 2 ^ r.slotLog)).filter (· < 2 ^ r.slotLog) := by
          simp [Array.getD_eq_getD_getElem?, Nat.mod_lt i pos]
        have drop : ∀ l : List ℕ, (l.map (i / 2 ^ r.slotLog * 2 ^ r.slotLog + ·)).filter
            (fun c => (lastCover (rs.filter (meets r)) c).isNone) =
            (if (rs.filter (meets r)).isEmpty then l else l.filter fun c =>
              (lastCover (rs.filter (meets r)) (i / 2 ^ r.slotLog * 2 ^ r.slotLog + c)).isNone).map
                (i / 2 ^ r.slotLog * 2 ^ r.slotLog + ·) := fun l => by
          split
          · next e => rw [List.isEmpty_iff.mp e]; simp [lastCover]
          · rw [List.filter_map]; rfl
        rw [read, ← drop, count_filter', slot_count _ pos, same]
        by_cases e : i / 2 ^ r.slotLog = c.val / 2 ^ r.slotLog
        · have hc : covers r c.val := by unfold covers at hi ⊢; rwa [← e]
          rw [lastCover_meets r rs c.val hc]
          simp [hi, e]
        · simp [e]
      · rw [ite_eq_right hi, ite_eq_right fun h => hi h.1, Nat.zero_add]
    refine cells.trans ?_
    rw [ih, ← Nat.add_assoc]
    congr 1
    unfold rangeCnt
    rw [lastCover]
    cases h : lastCover rs c.val with
    | some r' => simp
    | none =>
      by_cases e : i / 2 ^ r.slotLog = c.val / 2 ^ r.slotLog
      · have cov : covers r i ↔ covers r c.val := by unfold covers; rw [e]
        by_cases hc : covers r c.val <;> simp [cov, hc, e]
      · by_cases hc : covers r c.val <;> simp [hc, e]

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

/-- One side of a statement's matrices, built once: its ranges' slots and Δ's pairs by row. -/
structure Side where (slots : List Slots) (delta : Array (List ℕ))

/-- The side whose slot types' rows are `row` and whose Δ is d. -/
def sideOf (st : Stmt) (row : Kind → ℕ → List ℕ) (d : Array (ℕ × ℕ)) : Side :=
  ⟨slotsOf row st.c.ranges.toList, deltaRows (2 ^ st.c.kLog) d⟩

/-- **A deployed statement's row** on one side: its cells in each range's slots, then Δ's. -/
def statementRow (kLog : ℕ) (side : Side) (i : Fin (2 ^ kLog)) : List (Fin (2 ^ kLog)) :=
  let n : {n // n = 2 ^ kLog} := ⟨2 ^ kLog, rfl⟩
  side.slots.foldr (fun s => s.cells n i.val) (place n 0 (side.delta.getD i.val []) [])

theorem statementRow_count (st : Stmt) (row : Kind → ℕ → List ℕ) (side : Kind → ℕ → ℕ → ℕ)
    (same : ∀ k i c, (row k i).count c = side k i c) (d : Array (ℕ × ℕ)) (i c : Fin (2 ^ st.c.kLog)) :
    (statementRow st.c.kLog (sideOf st row d) i).count c = rangeCnt side st.c.ranges.toList i c + dCnt d i c := by
  rw [statementRow, sideOf, slots_count row side same, place_count]
  simp only [Nat.zero_add, List.map_id', List.count_nil, Nat.add_zero, deltaRows_count _ _ _ _ i.isLt]

end Constructions.FlockTyped.Deployed
