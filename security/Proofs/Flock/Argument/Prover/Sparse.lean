import Proofs.Flock.Claims.Complete.Honest

/-!
# The trace's products, computed

`FlockComplete.mulBlocks` reads every entry of a level-0 matrix, `2^kLog` a row, so no one runs it. `mulSparse` reads a
row's own columns: the slot the row lies in, its local matrix's row there, then Δ's pairs. `mulSparse_a`, `mulSparse_b`:
it is `mulBlocks` at `entryA` and `entryB`, for every statement whose ranges cover no column twice (`disjointRanges`).
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock FlockLevel3 Lookup

/-- The parity of `f` over a list. -/
def xorOver {α : Type} (l : List α) (f : α → Bool) : Bool := l.foldl (fun acc t => acc ^^ f t) false

/-- Row `i` of a sparse matrix times the bits `f`. -/
def sparseRow (m : Sparse) (f : ℕ → Bool) (i : ℕ) : Bool :=
  if i < m.rows then xorOver (List.range m.len[i]!) fun t => f (m.col i t) else false

/-- Row `i` of a lookup slot's table entries times the bits `f`. -/
def lookupRow (lk : Option LookupTable) (f : ℕ → Bool) (i : ℕ) : Bool :=
  match lk with
  | none => false
  | some t =>
    let nh := 2 ^ (t.n - t.lo)
    let nlo := 2 ^ t.lo
    if t.prod0 ≤ i ∧ i < t.prod0 + t.bits * nh then
      xorOver (List.range nlo) fun l =>
        (word t nlo (2 ^ t.bits - 1) ((i - t.prod0) % nh) l).testBit ((i - t.prod0) / nh) && f (t.loTop + l)
    else false

/-- A slot type's local A row times the bits `f`. -/
def slotRowA (st : Flock.Stmt) : Kind → (ℕ → Bool) → ℕ → Bool
  | .net n, f, i => sparseRow (st.c.nets.getD n default).2.a f i
  | .mask, f, i => f i
  | .comp, f, i => sparseRow st.leaf.comp.a f i

/-- A slot type's local B row times the bits `f`. -/
def slotRowB (st : Flock.Stmt) : Kind → (ℕ → Bool) → ℕ → Bool
  | .net n, f, i => sparseRow (st.c.nets.getD n default).2.b f i ^^ lookupRow (st.c.nets.getD n default).2.lookup f i
  | .mask, f, i => f i
  | .comp, f, i => sparseRow st.leaf.comp.b f i

/-- **A level-0 matrix times `z`, block by block**, from its slots' local rows `row` and Δ's pairs `delta`. -/
def mulSparse (st : Flock.Stmt) (row : Kind → (ℕ → Bool) → ℕ → Bool) (delta : Array (ℕ × ℕ)) (z : Array Bool) :
    Array Bool :=
  let nb := 2 ^ st.c.kLog
  let cover := (Array.range nb).map (lastCover st.c.ranges.toList)
  let base := (Array.range z.size).map fun a =>
    match cover[a % nb]! with
    | none => false
    | some rg =>
      let sl := 2 ^ rg.slotLog
      let j0 := a % nb / sl * sl
      let off := a / nb * nb + j0
      row rg.kind (fun c => decide (c < sl) && decide (j0 + c < nb) && z.getD (off + c) false) (a % nb % sl)
  ((List.range (z.size / nb + 1)).flatMap fun o => delta.toList.map (o, ·)).foldl (fun out q =>
    if q.2.1 < nb ∧ q.2.2 < nb ∧ z.getD (q.1 * nb + q.2.2) false then out.modify (q.1 * nb + q.2.1) (!·) else out) base

/-- No column lies in two of the ranges. -/
def disjointRanges (rs : List Range) : Prop :=
  rs.Pairwise fun r r' => ∀ c, covers r c → ¬ covers r' c

/-- The ranges' spans don't overlap, decidably. -/
def rangesApart (rs : List Range) : Bool :=
  decide (rs.Pairwise fun r r' => (r.pos0 + r.count) * 2 ^ r.slotLog ≤ r'.pos0 * 2 ^ r'.slotLog ∨
    (r'.pos0 + r'.count) * 2 ^ r'.slotLog ≤ r.pos0 * 2 ^ r.slotLog)

theorem disjoint_of_apart {rs : List Range} (h : rangesApart rs = true) : disjointRanges rs := by
  refine (of_decide_eq_true h).imp fun {r r'} hd c h1 h2 => ?_
  have p : ∀ k : ℕ, 0 < 2 ^ k := fun k => by positivity
  have a1 := (Nat.le_div_iff_mul_le (p _)).1 h1.1
  have b1 := (Nat.div_lt_iff_lt_mul (p _)).1 h1.2
  have a2 := (Nat.le_div_iff_mul_le (p _)).1 h2.1
  have b2 := (Nat.div_lt_iff_lt_mul (p _)).1 h2.2
  omega

/-! ## Parities -/

/-- A bit in `ZMod 2`. -/
def b2 (b : Bool) : ZMod 2 := if b then 1 else 0

theorem b2_xor (a b : Bool) : b2 (a ^^ b) = b2 a + b2 b := by cases a <;> cases b <;> decide
theorem b2_and (a b : Bool) : b2 (a && b) = b2 a * b2 b := by cases a <;> cases b <;> decide
theorem b2_inj {a b : Bool} (h : b2 a = b2 b) : a = b := by revert h; cases a <;> cases b <;> decide
theorem b2_decide (x : ZMod 2) : b2 (decide (x = 1)) = x := by revert x; decide

theorem b2_foldl {α : Type} (f : α → Bool) (l : List α) (x : Bool) :
    b2 (l.foldl (fun acc t => acc ^^ f t) x) = b2 x + (l.map fun t => b2 (f t)).sum := by
  induction l generalizing x with
  | nil => simp
  | cons a l ih => rw [List.foldl_cons, ih, b2_xor, List.map_cons, List.sum_cons, add_assoc]

theorem b2_xorOver {α : Type} (f : α → Bool) (l : List α) : b2 (xorOver l f) = (l.map fun t => b2 (f t)).sum := by
  rw [xorOver, b2_foldl]; simp [b2]

/-- Counting which `g t` is `c`, weighted by `F c`, is summing `F (g t)`. -/
theorem sum_count {α : Type} (l : List α) (g : α → ℕ) (F : ℕ → ZMod 2) (N : ℕ) (hF : ∀ c, N ≤ c → F c = 0) :
    ∑ c ∈ Finset.range N, ((l.filter fun t => decide (g t = c)).length : ZMod 2) * F c =
      (l.map fun t => F (g t)).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, ← ih]
    have : ∀ c, (((a :: l).filter fun t => decide (g t = c)).length : ZMod 2) * F c =
        (if g a = c then F c else 0) + ((l.filter fun t => decide (g t = c)).length : ZMod 2) * F c := by
      intro c
      by_cases h : g a = c
      · simp [h]; ring
      · simp [h]
    simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_range]
    split
    · rfl
    · rw [hF _ (by omega)]

theorem sparse_sum (m : Sparse) (i N : ℕ) (f : ℕ → Bool) (hf : ∀ c, N ≤ c → f c = false) :
    ∑ c ∈ Finset.range N, sparseEntry m i c * b2 (f c) = b2 (sparseRow m f i) := by
  unfold sparseEntry sparseRow
  split
  · rw [b2_xorOver, sum_count _ _ _ _ fun c hc => by rw [hf c hc]; rfl]
  · simp [b2]

theorem list_sum_range (g : ℕ → ZMod 2) (n : ℕ) : ((List.range n).map g).sum = ∑ l ∈ Finset.range n, g l := by
  induction n with
  | zero => simp
  | succ n ih => simp [List.range_succ, Finset.sum_range_succ, ih]

theorem sum_flatMap {α β : Type} (l : List α) (f : α → List β) (g : β → ZMod 2) :
    ((l.flatMap f).map g).sum = (l.map fun a => ((f a).map g).sum).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons]

theorem lookup_sum (lk : Option LookupTable) (i N : ℕ) (f : ℕ → Bool) (hf : ∀ c, N ≤ c → f c = false) :
    ∑ c ∈ Finset.range N, lookupEntry lk i c * b2 (f c) = b2 (lookupRow lk f i) := by
  cases lk with
  | none => simp [lookupEntry, lookupRow, b2]
  | some t =>
    unfold lookupEntry lookupRow
    dsimp only
    split
    · next hi =>
      rw [b2_xorOver, list_sum_range]
      set T : ℕ → Bool := fun l =>
        (word t (2 ^ t.lo) (2 ^ t.bits - 1) ((i - t.prod0) % 2 ^ (t.n - t.lo)) l).testBit
          ((i - t.prod0) / 2 ^ (t.n - t.lo)) with hT
      have h1 : ∀ l ∈ Finset.range (2 ^ t.lo), b2 (T l && f (t.loTop + l)) =
          ∑ c ∈ Finset.range N, if t.loTop + l = c then b2 (T l) * b2 (f c) else 0 := by
        intro l _
        rw [Finset.sum_ite_eq, b2_and]
        split
        · rfl
        · next h => rw [hf _ (by simpa using h)]; simp [b2]
      refine Eq.trans ?_ (Finset.sum_congr rfl h1).symm
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun c _ => ?_
      by_cases hc : t.loTop ≤ c ∧ c < t.loTop + 2 ^ t.lo
      · rw [Finset.sum_eq_single (c - t.loTop)]
        · rw [ite_eq_left (by omega : t.loTop + (c - t.loTop) = c)]
          congr 1
          by_cases hb : T (c - t.loTop) = true
          · rw [ite_eq_left ⟨hi.1, hi.2, hc.1, hc.2, hb⟩, hb]; rfl
          · rw [ite_eq_right fun h => hb h.2.2.2.2, Bool.eq_false_iff.2 hb]; rfl
        · intro l _ hl
          rw [ite_eq_right (by omega)]
        · intro h
          exact absurd (Finset.mem_range.2 (by omega)) h
      · rw [ite_eq_right fun h => hc ⟨h.2.2.1, h.2.2.2.1⟩, zero_mul, Finset.sum_eq_zero]
        intro l hl
        have := Finset.mem_range.1 hl
        rw [ite_eq_right (by omega)]
    · next hi =>
      rw [Finset.sum_eq_zero]
      · simp [b2]
      · intro c _
        rw [ite_eq_right (fun h => hi ⟨h.1, h.2.1⟩), zero_mul]

/-! ## A slot's row -/

/-- `row` is `entry` summed against the bits, in every slot type. -/
def RowIs (entry : Kind → ℕ → ℕ → ZMod 2) (row : Kind → (ℕ → Bool) → ℕ → Bool) : Prop :=
  ∀ k i N (f : ℕ → Bool), i < N → (∀ c, N ≤ c → f c = false) →
    ∑ c ∈ Finset.range N, entry k i c * b2 (f c) = b2 (row k f i)

theorem mask_sum {i N : ℕ} (f : ℕ → Bool) (hi : i < N) :
    ∑ c ∈ Finset.range N, (if i = c then (1 : ZMod 2) else 0) * b2 (f c) = b2 (f i) := by
  simp [hi]

theorem rowIs_a (st : Flock.Stmt) : RowIs (slotEntryA st) (slotRowA st) := by
  intro k i N f hi hf
  cases k with
  | net n => exact sparse_sum _ i N f hf
  | mask => exact mask_sum f hi
  | comp => exact sparse_sum _ i N f hf

theorem rowIs_b (st : Flock.Stmt) : RowIs (slotEntryB st) (slotRowB st) := by
  intro k i N f hi hf
  cases k with
  | net n =>
    simp only [slotEntryB, slotRowB, add_mul, Finset.sum_add_distrib, b2_xor]
    rw [sparse_sum _ i N f hf, lookup_sum _ i N f hf]
  | mask => exact mask_sum f hi
  | comp => exact sparse_sum _ i N f hf

/-! ## The covering range -/

theorem lastCover_foldl (rs : List Range) (c : ℕ) (x : Option Range) :
    rs.foldl (fun acc r => if covers r c then some r else acc) x = (lastCover rs c).or x := by
  unfold lastCover
  induction rs generalizing x with
  | nil => rfl
  | cons r rs ih =>
    rw [List.foldl_cons, List.foldl_cons, ih, ih (if covers r c then some r else none)]
    split
    · cases rs.foldl (fun acc r => if covers r c then some r else acc) none <;> rfl
    · cases rs.foldl (fun acc r => if covers r c then some r else acc) none <;> rfl

theorem lastCover_mem {rs : List Range} {c : ℕ} {r : Range} (h : lastCover rs c = some r) : r ∈ rs ∧ covers r c := by
  induction rs with
  | nil => cases h
  | cons a rs ih =>
    unfold lastCover at h
    rw [List.foldl_cons, lastCover_foldl] at h
    cases hl : lastCover rs c with
    | some b =>
      rw [hl] at h
      obtain rfl : b = r := by simpa using h
      exact ⟨List.mem_cons_of_mem _ (ih hl).1, (ih hl).2⟩
    | none =>
      rw [hl] at h
      by_cases ha : covers a c
      · rw [ite_eq_left ha] at h
        obtain rfl : a = r := by simpa using h
        exact ⟨List.mem_cons_self, ha⟩
      · rw [ite_eq_right ha] at h
        cases h

theorem lastCover_of_mem {rs : List Range} (hd : disjointRanges rs) {c : ℕ} {r : Range} (hr : r ∈ rs)
    (h : covers r c) : lastCover rs c = some r := by
  induction rs with
  | nil => cases hr
  | cons a rs ih =>
    obtain ⟨h1, h2⟩ := List.pairwise_cons.1 hd
    unfold lastCover
    rw [List.foldl_cons, lastCover_foldl]
    rcases List.mem_cons.1 hr with rfl | hr
    · cases hl : lastCover rs c with
      | some b => exact absurd (lastCover_mem hl).2 (h1 b (lastCover_mem hl).1 c h)
      | none => rw [ite_eq_left h]; rfl
    · rw [ih h2 hr]; rfl

theorem covers_slot {r : Range} {i j : ℕ} (h : i / 2 ^ r.slotLog = j / 2 ^ r.slotLog) : covers r i ↔ covers r j := by
  unfold covers; rw [h]

/-- **A row of the ranges' share**, summed over the block: its slot's local row. -/
theorem ranges_sum {st : Flock.Stmt} (hd : disjointRanges st.c.ranges.toList) {entry : Kind → ℕ → ℕ → ZMod 2}
    {row : Kind → (ℕ → Bool) → ℕ → Bool} (he : RowIs entry row) (nb r : ℕ) (g : ℕ → Bool) :
    ∑ j ∈ Finset.range nb, rangesEntry st entry r j * b2 (g j) =
      b2 (match lastCover st.c.ranges.toList r with
        | none => false
        | some rg => row rg.kind (fun c => decide (c < 2 ^ rg.slotLog) &&
            decide (r / 2 ^ rg.slotLog * 2 ^ rg.slotLog + c < nb) && g (r / 2 ^ rg.slotLog * 2 ^ rg.slotLog + c))
              (r % 2 ^ rg.slotLog)) := by
  cases hc : lastCover st.c.ranges.toList r with
  | none =>
    rw [Finset.sum_eq_zero]
    · rfl
    intro j _
    unfold rangesEntry
    split
    · next rg hj =>
      rw [ite_eq_right, zero_mul]
      intro h
      obtain ⟨h1, h2⟩ := lastCover_mem hj
      rw [lastCover_of_mem hd h1 ((covers_slot h).2 h2)] at hc
      cases hc
    · rw [zero_mul]
  | some rg =>
    dsimp only
    obtain ⟨h1, h2⟩ := lastCover_mem hc
    have hsl : 0 < 2 ^ rg.slotLog := by positivity
    set sl := 2 ^ rg.slotLog with hsld
    rw [← he rg.kind (r % sl) sl _ (Nat.mod_lt _ hsl) fun c h => by simp [Nat.not_lt.2 h]]
    have hE : ∀ j, rangesEntry st entry r j = if r / sl = j / sl then entry rg.kind (r % sl) (j % sl) else 0 := by
      intro j
      by_cases h : r / sl = j / sl
      · unfold rangesEntry
        rw [lastCover_of_mem hd h1 ((covers_slot h).1 h2)]
      · rw [ite_eq_right h]
        unfold rangesEntry
        split
        · next rg' hj =>
          split
          · next h' =>
            obtain ⟨h3, h4⟩ := lastCover_mem hj
            have := lastCover_of_mem hd h3 ((covers_slot h').2 h4)
            rw [hc] at this
            obtain rfl := Option.some.inj this
            exact absurd h' h
          · rfl
        · rfl
    have h3 : ∀ c ∈ Finset.range sl, entry rg.kind (r % sl) c * b2 (decide (c < sl) &&
        decide (r / sl * sl + c < nb) && g (r / sl * sl + c)) =
        ∑ j ∈ Finset.range nb, if r / sl * sl + c = j then entry rg.kind (r % sl) c * b2 (g j) else 0 := by
      intro c hc
      have := Finset.mem_range.1 hc
      rw [Finset.sum_ite_eq]
      by_cases hn : r / sl * sl + c < nb
      · simp [this, hn]
      · simp [hn, b2]
    rw [Finset.sum_congr rfl h3, Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hE]
    by_cases h : r / sl = j / sl
    · rw [ite_eq_left h, h, Finset.sum_eq_single (j % sl)]
      · rw [ite_eq_left (Nat.div_add_mod' j sl)]
      · intro c hc hne
        rw [ite_eq_right]
        intro hj
        exact hne (Nat.add_left_cancel (hj.trans (Nat.div_add_mod' j sl).symm))
      · intro h'
        exact absurd (Finset.mem_range.2 (Nat.mod_lt _ hsl)) h'
    · rw [ite_eq_right h, zero_mul, Finset.sum_eq_zero]
      intro c hc
      rw [ite_eq_right]
      rintro rfl
      apply h
      rw [Nat.mul_comm, Nat.mul_add_div hsl, Nat.div_eq_of_lt (Finset.mem_range.1 hc), Nat.add_zero]

/-! ## Δ's pairs -/

section Toggle

variable {β : Type} (C : β → Prop) [DecidablePred C] (idx : β → ℕ)

theorem toggle_size (l : List β) (out : Array Bool) :
    (l.foldl (fun out b => if C b then out.modify (idx b) (!·) else out) out).size = out.size := by
  induction l generalizing out with
  | nil => rfl
  | cons b l ih => rw [List.foldl_cons, ih]; split <;> simp

/-- A fold that flips entries leaves at `a` the parity of the flips there. -/
theorem toggle_get (l : List β) (out : Array Bool) {a : ℕ} (ha : a < out.size) :
    b2 (l.foldl (fun out b => if C b then out.modify (idx b) (!·) else out) out)[a]! =
      b2 out[a]! + (l.map fun b => if C b ∧ idx b = a then (1 : ZMod 2) else 0).sum := by
  induction l generalizing out with
  | nil => simp
  | cons b l ih =>
    rw [List.foldl_cons, List.map_cons, List.sum_cons]
    by_cases hC : C b
    · rw [ite_eq_left hC, ih _ (by simpa using ha), ← add_assoc]
      congr 1
      rw [getElem!_pos _ a (by simpa using ha), getElem!_pos out a ha, Array.getElem_modify]
      by_cases hi : idx b = a
      · rw [ite_eq_left hi, ite_eq_left ⟨hC, hi⟩]
        cases out[a] <;> decide
      · rw [ite_eq_right hi, ite_eq_right fun h => hi h.2, add_zero]
    · rw [ite_eq_right hC, ih _ ha, ite_eq_right fun h => hC h.1, zero_add]

end Toggle

/-- Δ's pairs at row `r`, summed over the block. -/
theorem delta_sum (l : List (ℕ × ℕ)) (r nb : ℕ) (g : ℕ → Bool) :
    ∑ j ∈ Finset.range nb, ((l.filter (· = (r, j))).length : ZMod 2) * b2 (g j) =
      (l.map fun p => if p.1 = r ∧ p.2 < nb ∧ g p.2 = true then (1 : ZMod 2) else 0).sum := by
  induction l with
  | nil => simp
  | cons p l ih =>
    rw [List.map_cons, List.sum_cons, ← ih]
    have : ∀ j, (((p :: l).filter (· = (r, j))).length : ZMod 2) * b2 (g j) =
        (if p.2 = j then (if p.1 = r then b2 (g j) else 0) else 0) +
          ((l.filter (· = (r, j))).length : ZMod 2) * b2 (g j) := by
      intro j
      obtain ⟨p1, p2⟩ := p
      by_cases h1 : p1 = r <;> by_cases h2 : p2 = j
      · simp [h1, h2]; ring
      all_goals simp [h1, h2]
    simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_range]
    congr 1
    by_cases h1 : p.1 = r <;> by_cases h2 : p.2 < nb <;> cases h3 : g p.2 <;> simp [h1, h2, h3, b2]

/-! ## The product -/

theorem mulBlocks_get (entry : ℕ → ℕ → Bool) (kLog : ℕ) (z : Array Bool) {a : ℕ} (ha : a < z.size) :
    b2 (FlockComplete.mulBlocks entry kLog z)[a]! =
      ∑ j ∈ Finset.range (2 ^ kLog), b2 (entry (a % 2 ^ kLog) j) * b2 z[a / 2 ^ kLog * 2 ^ kLog + j]! := by
  unfold FlockComplete.mulBlocks
  dsimp only
  rw [getElem!_pos _ a (by simpa using ha), Array.getElem_map, Array.getElem_range]
  have : (fun (acc : Bool) (j : ℕ) => if (entry (a % 2 ^ kLog) j && z[a / 2 ^ kLog * 2 ^ kLog + j]!) = true then !acc
      else acc) = fun acc j => acc ^^ (entry (a % 2 ^ kLog) j && z[a / 2 ^ kLog * 2 ^ kLog + j]!) := by
    funext acc j
    cases acc <;> cases (entry (a % 2 ^ kLog) j && z[a / 2 ^ kLog * 2 ^ kLog + j]!) <;> rfl
  rw [this, b2_foldl, list_sum_range, show b2 false = 0 from rfl, zero_add]
  exact Finset.sum_congr rfl fun j _ => b2_and _ _

/-- **The sparse product is the dense one**, for a slot's rows `row` that are `entry`'s. -/
theorem mulSparse_eq {st : Flock.Stmt} (hd : disjointRanges st.c.ranges.toList) {entry : Kind → ℕ → ℕ → ZMod 2}
    {row : Kind → (ℕ → Bool) → ℕ → Bool} (he : RowIs entry row) (delta : Array (ℕ × ℕ)) (z : Array Bool) :
    mulSparse st row delta z =
      FlockComplete.mulBlocks (fun r j => decide (rangesEntry st entry r j + deltaEntry delta r j = 1)) st.c.kLog z := by
  have hz : ∀ i, z.getD i false = z[i]! := fun i => by simp [Array.getD_eq_getD_getElem?, getElem!_def]; cases z[i]? <;> rfl
  have hs1 : (mulSparse st row delta z).size = z.size := by
    unfold mulSparse
    simp only [hz]
    rw [toggle_size (C := fun q : ℕ × ℕ × ℕ => q.2.1 < 2 ^ st.c.kLog ∧ q.2.2 < 2 ^ st.c.kLog ∧
      z[q.1 * 2 ^ st.c.kLog + q.2.2]! = true) (idx := fun q => q.1 * 2 ^ st.c.kLog + q.2.1)]
    simp
  have hs2 : (FlockComplete.mulBlocks (fun r j => decide (rangesEntry st entry r j + deltaEntry delta r j = 1))
      st.c.kLog z).size = z.size := by simp [FlockComplete.mulBlocks]
  refine Array.ext (hs1.trans hs2.symm) fun a h1 h2 => b2_inj ?_
  have ha : a < z.size := hs1 ▸ h1
  rw [← getElem!_pos _ a h1, ← getElem!_pos _ a h2, mulBlocks_get _ _ _ ha]
  simp only [b2_decide, add_mul, Finset.sum_add_distrib]
  rw [ranges_sum hd he (2 ^ st.c.kLog) (a % 2 ^ st.c.kLog) fun j => z[a / 2 ^ st.c.kLog * 2 ^ st.c.kLog + j]!]
  simp only [deltaEntry]
  rw [delta_sum delta.toList (a % 2 ^ st.c.kLog) (2 ^ st.c.kLog) fun j => z[a / 2 ^ st.c.kLog * 2 ^ st.c.kLog + j]!]
  have hnb : 0 < 2 ^ st.c.kLog := by positivity
  unfold mulSparse
  simp only [hz]
  set nb := 2 ^ st.c.kLog with hnbd
  rw [toggle_get (C := fun q : ℕ × ℕ × ℕ => q.2.1 < nb ∧ q.2.2 < nb ∧ z[q.1 * nb + q.2.2]! = true)
    (idx := fun q => q.1 * nb + q.2.1) _ _ (by simpa using ha)]
  congr 1
  · rw [getElem!_pos _ a (by simpa using ha), Array.getElem_map, Array.getElem_range,
      getElem!_pos _ (a % nb) (by simpa using Nat.mod_lt _ hnb), Array.getElem_map, Array.getElem_range]
    cases lastCover st.c.ranges.toList (a % nb) with
    | none => rfl
    | some rg => simp only [Nat.add_assoc]
  · rw [sum_flatMap]
    simp only [List.map_map, Function.comp_def]
    rw [list_sum_range, Finset.sum_eq_single (a / nb)]
    · congr 1
      refine List.map_congr_left fun p _ => ?_
      refine if_congr ?_ rfl rfl
      constructor
      · rintro ⟨⟨h3, h4, h5⟩, h6⟩
        exact ⟨Nat.add_left_cancel (h6.trans (Nat.div_add_mod' a nb).symm), h4, h5⟩
      · rintro ⟨h3, h4, h5⟩
        exact ⟨⟨h3 ▸ Nat.mod_lt _ hnb, h4, h5⟩, by rw [h3]; exact Nat.div_add_mod' a nb⟩
    · intro o _ ho
      refine List.sum_eq_zero fun x hx => ?_
      obtain ⟨p, -, rfl⟩ := List.mem_map.1 hx
      rw [ite_eq_right]
      rintro ⟨⟨h3, -, -⟩, h6⟩
      apply ho
      rw [← h6, Nat.mul_comm, Nat.mul_add_div hnb, Nat.div_eq_of_lt h3, Nat.add_zero]
    · intro h
      exact absurd (Finset.mem_range.2 (Nat.lt_succ_of_le (Nat.div_le_div_right ha.le))) h

/-- **The trace, computed**: `FlockComplete.traceOf`'s products by `mulSparse`. -/
def traceFast (st : Flock.Stmt) (hid : Array Bool) (off : ℕ) : FlockComplete.Trace :=
  let z := (Array.range (2 ^ st.m)).map fun a => hid.getD (off + a) false
  { z, az := mulSparse st (slotRowA st) st.da z, bz := mulSparse st (slotRowB st) st.db z }

/-- **`traceFast` is `traceOf`** at every statement whose ranges are disjoint. -/
theorem traceFast_eq {st : Flock.Stmt} (hd : disjointRanges st.c.ranges.toList) (hid : Array Bool) (off : ℕ) :
    traceFast st hid off = FlockComplete.traceOf st hid off := by
  unfold traceFast FlockComplete.traceOf
  dsimp only
  rw [mulSparse_eq hd (rowIs_a st), mulSparse_eq hd (rowIs_b st)]
  rfl

end FlockArgument.Prover
