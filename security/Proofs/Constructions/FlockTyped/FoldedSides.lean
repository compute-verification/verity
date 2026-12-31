module

public import Proofs.Constructions.FlockTyped.DeployedRows
public import Proofs.Constructions.FlockTyped.LincheckTables

/-! **The circuit's folded row, from its slots** (`foldedRowSides`). `foldedRow` visits every cell of every row. The rows of
a deployed statement are a side's (`statementRow`): ranges of copies of one slot, and Δ. A slot at position q sees the
point's low coordinates at its own cells and the high ones at q, so a range's share is its slot folded once, times one
sum over its positions (`Slots.block_sum`). A range that is cut by a later one, or not aligned to its slots, is folded
cell by cell. The result is `foldedRow`'s, for every side (`foldedRowSides_eq`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Finset

section defs
variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1]

/-- A cell at column c, of weight w, added to the 64 entries: its column's block at the coins `col`. -/
def putCell (col : ℕ → F) (w : F) (out : Vector F 64) (c : ℕ) : Vector F 64 :=
  out.set (c % 64) (out[c % 64]'(Nat.mod_lt _ (by decide)) + w * col (c / 64)) (Nat.mod_lt _ (by decide))

/-- Rows 0 to n − 1, cell by cell: row i weighs skip(i mod 64)·row(i / 64). -/
def putRows (skip : Vector F 64) (row col : ℕ → F) (n : ℕ) (cells : ℕ → List ℕ) (out : Vector F 64) : Vector F 64 :=
  Nat.fold n (fun i _ out => match cells i with
    | [] => out
    | c :: cs => (c :: cs).foldl (putCell col (skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64))) out) out

/-- Rows 0 to n − 1 added up by column: row i's weight, skip(i mod 64)·row(i / 64), at each column its cells list. -/
def columnSums (skip : Vector F 64) (row : ℕ → F) (n : ℕ) (cells : ℕ → List ℕ) : Vector F n :=
  Nat.fold n (fun i _ out => match cells i with
    | [] => out
    | c :: cs =>
      let w := skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64)
      (c :: cs).foldl (fun out c => if h : c < n then out.set c (out[c] + w) else out) out) (Vector.replicate n 0)

/-- log₂ of a slot's blocks of 64 columns. -/
def Slots.log (s : Slots) : ℕ := Nat.log2 s.size - 6

/-- Whether a range is whole copies of its slot inside a block of 2^kLog columns, none cut by a later range. -/
def Slots.whole (s : Slots) (kLog : ℕ) : Bool :=
  decide (s.log ≤ kLog - 6 ∧ s.size = 2 ^ s.log * 64 ∧ s.start / s.size * s.size = s.start ∧
    s.stop / s.size * s.size = s.stop ∧ s.stop ≤ 2 ^ kLog) && s.later.isEmpty && s.rows.all fun row => row.all (· < s.size)

theorem Slots.log_le {s : Slots} {kLog : ℕ} (h : s.whole kLog = true) : s.log ≤ kLog - 6 := by
  simp only [Slots.whole, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.1

/-- A slot's own 64 entries, at the point's low coordinates: its columns' sums, then each column at its block's coin. -/
def Slots.share (s : Slots) {k : ℕ} (le : s.log ≤ k) (skip : Vector F 64) (ρ r : Fin k → F) : Vector F 64 :=
  let row := eqTable fun j : Fin s.log => ρ ⟨j.val, by omega⟩
  let col := eqTable fun j : Fin s.log => r ⟨j.val, by omega⟩
  let sums := columnSums skip (entryMod row) s.size (s.rows.getD · [])
  Vector.ofFn fun e : Fin 64 => (List.range (2 ^ s.log)).foldl (fun acc u =>
    acc + entryOr 0 sums (u * 64 + e.val) * entryMod col u) 0

/-- What the range's positions scale it by, at the high coordinates. -/
def Slots.scale (s : Slots) {k : ℕ} (le : s.log ≤ k) (ρ r : Fin k → F) : F :=
  let row := eqTable fun j : Fin (k - s.log) => ρ ⟨s.log + j.val, by omega⟩
  let col := eqTable fun j : Fin (k - s.log) => r ⟨s.log + j.val, by omega⟩
  (List.range (s.stop / s.size - s.start / s.size)).foldl (fun acc q =>
    acc + entryMod row (s.start / s.size + q) * entryMod col (s.start / s.size + q)) 0

/-- One side's 64 entries: each range's, by its slot where it is whole copies, then Δ's. -/
def sideFold (kLog : ℕ) (side : Side) (skip : Vector F 64) (ρ r : Fin (kLog - 6) → F) : Vector F 64 :=
  let n : {n // n = 2 ^ kLog} := ⟨2 ^ kLog, rfl⟩
  let row := eqTable ρ
  let col := eqTable r
  let out := side.slots.foldl (fun out s =>
    if h : s.whole kLog = true then
      let share := s.share (Slots.log_le h) skip ρ r
      let scale := s.scale (Slots.log_le h) ρ r
      Vector.ofFn fun e : Fin 64 => out[e] + scale * share[e]
    else putRows skip (entryMod row) (entryMod col) n.val (fun i => (s.cells n i []).map Fin.val) out) (Vector.replicate 64 0)
  putRows skip (entryMod row) (entryMod col) n.val (fun i => (place n 0 (side.delta.getD i []) []).map Fin.val) out

/-- **`foldedRow` of the constraints whose rows are the two sides'**, from their slots. `foldedRow` reads the rows alone,
which any constraints have; the slots are a deployed statement's, and a verifier folds each once. -/
def foldedRowSides (lagrange : F → Fin 64 → F) (kLog : ℕ) (a b : Side) (pin : ℕ) (z : F) (ρ : Fin (kLog - 6) → F) (α β : F)
    (r : Fin (kLog - 6) → F) : Vector F 64 :=
  let skip := Vector.ofFn (lagrange z)
  let left := sideFold kLog a skip ρ fun j => r j.rev
  let right := sideFold kLog b skip ρ fun j => r j.rev
  putCell (eqAt fun j => r j.rev) β (Vector.ofFn fun e : Fin 64 => left[e] * α + right[e]) pin

end defs

section law
variable {F : Type} [Field F]

theorem putCell_foldl (col : ℕ → F) (w : F) (e : ℕ) (he : e < 64) (l : List ℕ) (out : Vector F 64) :
    (l.foldl (putCell col w) out)[e] = out[e] + (l.map fun c => if c % 64 = e then w * col (c / 64) else 0).sum :=
  set_foldl (fun c : ℕ => c % 64) (fun _ => Nat.mod_lt _ (by decide)) (fun c => w * col (c / 64)) e he l out

/-- What a row's cells add to entry e. -/
def cellSum (skip : Vector F 64) (row col : ℕ → F) (e i : ℕ) (cells : List ℕ) : F :=
  (cells.map fun c => if c % 64 = e then skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64) * col (c / 64) else 0).sum

theorem nat_fold {α : Type} (f : α → ℕ → α) (a : α) : ∀ n : ℕ, Nat.fold n (fun i _ x => f x i) a = (List.range n).foldl f a
  | 0 => by rw [Nat.fold_zero]; rfl
  | n + 1 => by rw [Nat.fold_succ, nat_fold f a n, List.range_succ, List.foldl_append]; rfl

theorem putRows_get (skip : Vector F 64) (row col : ℕ → F) (n : ℕ) (cells : ℕ → List ℕ) (out : Vector F 64) (e : ℕ)
    (he : e < 64) : (putRows skip row col n cells out)[e] = out[e] + ∑ i ∈ range n, cellSum skip row col e i (cells i) := by
  have step : ∀ (out : Vector F 64) (i : ℕ), (match cells i with
      | [] => out
      | c :: cs => (c :: cs).foldl (putCell col (skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64))) out) =
        (cells i).foldl (putCell col (skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64))) out := fun out i => by
    cases cells i <;> rfl
  have go : ∀ (l : List ℕ) (out : Vector F 64),
      (l.foldl (fun out i => (cells i).foldl (putCell col (skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64))) out) out)[e] =
        out[e] + (l.map fun i => cellSum skip row col e i (cells i)).sum := by
    intro l
    induction l with
    | nil => simp
    | cons i l ih => intro out; rw [List.foldl_cons, ih, putCell_foldl _ _ _ he, List.map_cons, List.sum_cons, add_assoc]; rfl
  have unfolded : putRows skip row col n cells out =
      Nat.fold n (fun i _ out => (cells i).foldl (putCell col (skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64))) out) out := by
    simp only [putRows, step]
  rw [unfolded, nat_fold (fun out i => (cells i).foldl (putCell col (skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64))) out), go,
    range_sum]

/-- A column's sum: its rows' weights, each as often as the row lists it. -/
theorem columnSums_get (skip : Vector F 64) (row : ℕ → F) (n : ℕ) (cells : ℕ → List ℕ) (d : ℕ) (hd : d < n) :
    (columnSums skip row n cells)[d] = ∑ i ∈ range n,
      ((cells i).map fun c => if c = d then skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64) else 0).sum := by
  let w := fun i => skip[i % 64]'(Nat.mod_lt _ (by decide)) * row (i / 64)
  let put := fun (w : F) (out : Vector F n) (c : ℕ) => if h : c < n then out.set c (out[c] + w) else out
  have cell : ∀ (w : F) (l : List ℕ) (out : Vector F n),
      (l.foldl (put w) out)[d] = out[d] + (l.map fun c => if c = d then w else 0).sum := by
    intro w l
    induction l with
    | nil => simp
    | cons c l ih =>
      intro out
      rw [List.foldl_cons, ih, List.map_cons, List.sum_cons, ← add_assoc]
      congr 1
      by_cases hc : c < n
      · simp only [put, hc, ↓reduceDIte, Vector.getElem_set]
        split
        · next h => subst h; rfl
        · rw [add_zero]
      · simp only [put, hc, ↓reduceDIte]
        rw [ite_eq_right (by omega), add_zero]
  have step : ∀ (out : Vector F n) (i : ℕ), (match cells i with
      | [] => out
      | c :: cs => (c :: cs).foldl (put (w i)) out) = (cells i).foldl (put (w i)) out := fun out i => by cases cells i <;> rfl
  have go : ∀ (l : List ℕ) (out : Vector F n), (l.foldl (fun out i => (cells i).foldl (put (w i)) out) out)[d] =
      out[d] + (l.map fun i => ((cells i).map fun c => if c = d then w i else 0).sum).sum := by
    intro l
    induction l with
    | nil => simp
    | cons i l ih => intro out; rw [List.foldl_cons, ih, cell, List.map_cons, List.sum_cons, add_assoc]
  have unfolded : columnSums skip row n cells =
      Nat.fold n (fun i _ out => (cells i).foldl (put (w i)) out) (Vector.replicate n 0) := by
    simp only [← step]; rfl
  rw [unfolded, nat_fold (fun out i => (cells i).foldl (put (w i)) out), go, range_sum, Vector.getElem_replicate, zero_add]

theorem cellSum_append (skip : Vector F 64) (row col : ℕ → F) (e i : ℕ) (l m : List ℕ) :
    cellSum skip row col e i (l ++ m) = cellSum skip row col e i l + cellSum skip row col e i m := by
  simp [cellSum]

theorem place_append {N : ℕ} (n : {n // n = N}) (base : ℕ) (rest : List (Fin N)) : ∀ row : List ℕ,
    place n base row rest = place n base row [] ++ rest
  | [] => rfl
  | c :: row => by
    unfold place
    split
    · rw [place_append n base rest row]; rfl
    · exact place_append n base rest row

theorem place_whole {N : ℕ} (n : {n // n = N}) (base : ℕ) : ∀ row : List ℕ, (∀ c ∈ row, base + c < N) →
    (place n base row []).map Fin.val = row.map (base + ·)
  | [], _ => rfl
  | c :: row, h => by
    have hc : base + c < n.val := by rw [n.property]; exact h c List.mem_cons_self
    unfold place
    rw [dite_eq_left hc, List.map_cons, List.map_cons, place_whole n base row fun d hd => h d (List.mem_cons_of_mem _ hd)]

theorem cells_append (s : Slots) {N : ℕ} (n : {n // n = N}) (i : ℕ) (rest : List (Fin N)) :
    s.cells n i rest = s.cells n i [] ++ rest := by
  unfold Slots.cells
  split
  · exact place_append ..
  · rfl

/-- A slot's entries are its rows' cells' sums, where its cells are its own columns. -/
theorem Slots.share_get (s : Slots) {k : ℕ} (le : s.log ≤ k) (size : s.size = 2 ^ s.log * 64)
    (small : ∀ t, ∀ c ∈ s.rows.getD t [], c < s.size) (skip : Vector F 64) (ρ r : Fin k → F) (e : ℕ) (he : e < 64) :
    (s.share le skip ρ r)[e] = ∑ t ∈ range s.size, cellSum skip (eqAt fun j : Fin s.log => ρ ⟨j.val, by omega⟩)
      (eqAt fun j : Fin s.log => r ⟨j.val, by omega⟩) e t (s.rows.getD t []) := by
  simp only [Slots.share, entryMod_eqTable, Vector.getElem_ofFn]
  rw [foldl_range]
  have entry : ∀ u ∈ range (2 ^ s.log), entryOr 0 (columnSums skip (eqAt fun j : Fin s.log => ρ ⟨j.val, by omega⟩) s.size
      (s.rows.getD · [])) (u * 64 + e) = ∑ t ∈ range s.size, ((s.rows.getD t []).map fun c => if c = u * 64 + e then
        skip[t % 64]'(Nat.mod_lt _ (by decide)) * eqAt (fun j : Fin s.log => ρ ⟨j.val, by omega⟩) (t / 64) else 0).sum := fun u hu => by
    have hd : u * 64 + e < s.size := by have := Finset.mem_range.mp hu; rw [size]; omega
    rw [entryOr, dite_eq_left hd, columnSums_get _ _ _ _ _ hd]
  rw [Finset.sum_congr rfl fun u hu => by rw [entry u hu, Finset.sum_mul], Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  have inside := small t
  revert inside
  generalize s.rows.getD t [] = l
  intro inside
  induction l with
  | nil => simp [cellSum]
  | cons c l ih =>
    have hc := inside c List.mem_cons_self
    simp only [List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib, cellSum]
    refine congrArg₂ (· + ·) ?_ (ih fun d hd => inside d (List.mem_cons_of_mem _ hd))
    by_cases m : c % 64 = e
    · rw [ite_eq_left m, Finset.sum_eq_single_of_mem (c / 64) (Finset.mem_range.mpr (by rw [size] at hc; omega)) fun u _ ne => by
        rw [ite_eq_right (by omega), zero_mul], ite_eq_left (by omega)]
    · rw [ite_eq_right m]
      exact Finset.sum_eq_zero fun u _ => by rw [ite_eq_right (by omega), zero_mul]

/-- **A range of whole slots**: its cells' sum is its slot's, scaled by its positions'. -/
theorem Slots.block_sum (s : Slots) {kLog : ℕ} (six : 6 ≤ kLog) (h : s.whole kLog = true) (skip : Vector F 64)
    (ρ r : Fin (kLog - 6) → F) (e : ℕ) (he : e < 64) :
    ∑ i ∈ range (2 ^ kLog), cellSum skip (eqAt ρ) (eqAt r) e i ((s.cells ⟨2 ^ kLog, rfl⟩ i []).map Fin.val) =
      s.scale (Slots.log_le h) ρ r * (s.share (Slots.log_le h) skip ρ r)[e] := by
  have le := Slots.log_le h
  simp only [Slots.whole, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨-, size, start, stop, inside⟩, later⟩, rows⟩ := h
  have small : ∀ t, ∀ c ∈ s.rows.getD t [], c < s.size := fun t c hc => by
    rw [Array.getD_eq_getD_getElem?] at hc
    by_cases ht : t < s.rows.size
    · rw [Array.getElem?_eq_getElem ht, Option.getD_some] at hc
      have := (Array.all_eq_true.mp rows) t ht
      simpa using (List.all_eq_true.mp this) c hc
    · rw [Array.getElem?_eq_none (by omega)] at hc
      cases hc
  have pos : 0 < s.size := by rw [size]; positivity
  set h := s.log
  set q₀ := s.start / s.size
  set q₁ := s.stop / s.size
  have whole : 2 ^ kLog = 2 ^ (kLog - 6 - h) * s.size := by
    rw [size, ← mul_assoc, ← pow_add, show (64 : ℕ) = 2 ^ 6 from rfl, ← pow_add]
    congr 1
    omega
  have last : q₁ ≤ 2 ^ (kLog - 6 - h) := by
    rw [← stop, whole] at inside
    exact Nat.le_of_mul_le_mul_right inside pos
  -- the weights at a slot's cells split at the slot's position
  have split : ∀ (p : Fin (kLog - 6) → F) (q c : ℕ), c < s.size → eqAt p ((q * s.size + c) / 64) =
      eqAt (fun j : Fin h => p ⟨j.val, by omega⟩) (c / 64) * eqAt (fun j : Fin (kLog - 6 - h) => p ⟨h + j.val, by omega⟩) q := by
    intro p q c hc
    rw [show (q * s.size + c) / 64 = c / 64 + 2 ^ h * q by
      rw [size, show q * (2 ^ h * 64) + c = 64 * (2 ^ h * q) + c by ring, Nat.mul_add_div (by decide), add_comm]]
    exact eqAt_add (by omega) p (by rw [size] at hc; omega) q
  have row : ∀ q t, t < s.size → cellSum skip (eqAt ρ) (eqAt r) e (q * s.size + t)
      ((s.cells ⟨2 ^ kLog, rfl⟩ (q * s.size + t) []).map Fin.val) = if q₀ ≤ q ∧ q < q₁ then
        (eqAt (fun j : Fin (kLog - 6 - h) => ρ ⟨h + j.val, by omega⟩) q * eqAt (fun j : Fin (kLog - 6 - h) => r ⟨h + j.val, by omega⟩) q) *
          cellSum skip (eqAt fun j : Fin h => ρ ⟨j.val, by omega⟩) (eqAt fun j : Fin h => r ⟨j.val, by omega⟩) e t (s.rows.getD t [])
        else 0 := by
    intro q t ht
    have at_ : s.start ≤ q * s.size + t ∧ q * s.size + t < s.stop ↔ q₀ ≤ q ∧ q < q₁ := by
      rw [← start, ← stop]
      constructor
      · rintro ⟨a, b⟩
        exact ⟨Nat.lt_succ_iff.mp (Nat.lt_of_mul_lt_mul_right (a := s.size) (by rw [Nat.succ_mul]; omega)),
          Nat.lt_of_mul_lt_mul_right (a := s.size) (by omega)⟩
      · rintro ⟨a, b⟩
        have a' := Nat.mul_le_mul_right s.size a
        have b' := Nat.mul_le_mul_right s.size (Nat.succ_le_of_lt b)
        rw [Nat.succ_mul] at b'
        exact ⟨by omega, by omega⟩
    unfold Slots.cells
    by_cases hq : q₀ ≤ q ∧ q < q₁
    · have top : q * s.size + s.size ≤ 2 ^ kLog := by
        rw [whole, ← Nat.succ_mul]; exact Nat.mul_le_mul_right _ (by omega)
      have div : (q * s.size + t) / s.size = q := by
        rw [mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt ht, add_zero]
      have mod : (q * s.size + t) % s.size = t := by rw [mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt ht]
      rw [ite_eq_left (at_.mpr hq), ite_eq_left hq]
      simp only [later, ↓reduceIte, div, mod]
      rw [place_whole _ _ _ fun c hc => by have := small t c hc; omega, cellSum, cellSum, List.map_map, ← List.sum_map_mul_left]
      refine congrArg List.sum (List.map_congr_left fun c hc => ?_)
      have hc := small t c hc
      have m : ∀ x, (q * s.size + x) % 64 = x % 64 := fun x => by rw [size, ← mul_assoc]; omega
      simp only [Function.comp, m, split _ q _ hc, split _ q _ ht]
      split
      · ring
      · rw [mul_zero]
    · rw [ite_eq_right (mt at_.mp hq), ite_eq_right hq]
      rfl
  rw [show range (2 ^ kLog) = range (2 ^ (kLog - 6 - h) * s.size) from congrArg range whole, sum_range_mul,
    Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun t ht => row q t (Finset.mem_range.mp ht)]
  have scale : s.scale le ρ r = ∑ q ∈ range (2 ^ (kLog - 6 - h)), if q₀ ≤ q ∧ q < q₁ then
      eqAt (fun j : Fin (kLog - 6 - h) => ρ ⟨h + j.val, by omega⟩) q * eqAt (fun j : Fin (kLog - 6 - h) => r ⟨h + j.val, by omega⟩) q else 0 := by
    simp only [Slots.scale, entryMod_eqTable]
    let g : ℕ → F := fun q => eqAt (fun j : Fin (kLog - 6 - h) => ρ ⟨h + j.val, by omega⟩) q *
      eqAt (fun j : Fin (kLog - 6 - h) => r ⟨h + j.val, by omega⟩) q
    refine (foldl_range (fun q => g (q₀ + q)) _).trans ?_
    rw [← Finset.sum_filter]
    refine (Finset.sum_Ico_eq_sum_range g q₀ q₁).symm.trans ?_
    refine Finset.sum_congr ?_ fun _ _ => rfl
    ext q
    simp only [Finset.mem_Ico, Finset.mem_filter, Finset.mem_range]
    omega
  rw [scale, Finset.sum_mul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [s.share_get le size small skip ρ r e he]
  split
  · rw [← Finset.mul_sum]
  · simp

/-- One side's entries are its rows' cells' sums. -/
theorem sideFold_get {kLog : ℕ} (six : 6 ≤ kLog) (side : Side) (skip : Vector F 64) (ρ r : Fin (kLog - 6) → F) (e : ℕ) (he : e < 64) :
    (sideFold kLog side skip ρ r)[e] =
      ∑ i : Fin (2 ^ kLog), cellSum skip (eqAt ρ) (eqAt r) e i ((statementRow kLog side i).map Fin.val) := by
  let n : {n // n = 2 ^ kLog} := ⟨2 ^ kLog, rfl⟩
  have ranges : ∀ (l : List Slots) (out : Vector F 64), (l.foldl (fun out s =>
      if h : s.whole kLog = true then
        Vector.ofFn fun e : Fin 64 => out[e] + s.scale (Slots.log_le h) ρ r * (s.share (Slots.log_le h) skip ρ r)[e]
      else putRows skip (eqAt ρ) (eqAt r) (2 ^ kLog) (fun i => (s.cells n i []).map Fin.val) out) out)[e] = out[e] +
        ∑ i ∈ range (2 ^ kLog), cellSum skip (eqAt ρ) (eqAt r) e i ((l.foldr (fun s => s.cells n i) []).map Fin.val) := by
    intro l
    induction l with
    | nil => intro out; simp [cellSum]
    | cons s l ih =>
      intro out
      simp only [List.foldr_cons]
      simp only [cells_append s n _ (List.foldr _ _ _), List.map_append, cellSum_append, Finset.sum_add_distrib]
      rw [List.foldl_cons, ih, ← add_assoc]
      congr 1
      split
      · next h =>
        rw [Vector.getElem_ofFn]
        exact congrArg (out[e] + ·) (Slots.block_sum s six h skip ρ r e he).symm
      · rw [putRows_get _ _ _ _ _ _ _ he]
  have rest : ∀ (l : List Slots) (i : ℕ) (t : List (Fin (2 ^ kLog))),
      l.foldr (fun s => s.cells n i) t = l.foldr (fun s => s.cells n i) [] ++ t := by
    intro l i t
    induction l with
    | nil => rfl
    | cons s l ih => rw [List.foldr_cons, List.foldr_cons, ih, cells_append s n i (_ ++ t), cells_append s n i (List.foldr _ _ _), List.append_assoc]
  refine Eq.trans ?_ (Fin.sum_univ_eq_sum_range (fun i => cellSum skip (eqAt ρ) (eqAt r) e i
    ((side.slots.foldr (fun s => s.cells n i) (place n 0 (side.delta.getD i []) [])).map Fin.val)) _).symm
  simp only [sideFold, entryMod_eqTable]
  rw [putRows_get _ _ _ _ _ _ _ he, ranges, Vector.getElem_replicate, zero_add, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [rest side.slots i (place _ _ _ _), List.map_append, cellSum_append]

variable [CharP F 2]

/-- `foldedRow`, entry by entry, as its rows' cells' sums. -/
theorem foldedRow_get (lagrange : F → Fin 64 → F) (S : Constraints) (z : F) (ρ : Fin (S.m - 6) → F) (α β : F)
    (r : Fin (S.kLog - 6) → F) (e : ℕ) (he : e < 64) :
    (foldedRow lagrange S z ρ α β r)[e] = (∑ i : Fin (2 ^ S.kLog),
      (cellSum (Vector.ofFn (lagrange z)) (eqAt (S.inner ρ)) (eqAt fun j => r j.rev) e i ((S.rowsA i).map Fin.val) * α +
        cellSum (Vector.ofFn (lagrange z)) (eqAt (S.inner ρ)) (eqAt fun j => r j.rev) e i ((S.rowsB i).map Fin.val))) +
      if S.pin.val % 64 = e then β * eqAt (fun j => r j.rev) (S.pin.val / 64) else 0 := by
  -- a column's weight at entry e of the fold
  let w : Fin (2 ^ S.kLog) → F := fun c => if c.val % 64 = e then eqAt (fun j => r j.rev) (c.val / 64) else 0
  have cells : ∀ (i : Fin (2 ^ S.kLog)) (row : List (Fin (2 ^ S.kLog))),
      cellSum (Vector.ofFn (lagrange z)) (eqAt (S.inner ρ)) (eqAt fun j => r j.rev) e i (row.map Fin.val) =
        ∑ c, w c * (lagrange z ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ * eqAt (S.inner ρ) (i.val / 64) *
          if rowBit row c then 1 else 0) := fun i row => by
    simp only [rowBit_sum, cellSum, Vector.getElem_ofFn]
    induction row with
    | nil => simp
    | cons c row ih =>
      simp only [List.map_cons, List.sum_cons, ih, mul_add, Finset.sum_add_distrib, mul_ite, mul_one, mul_zero,
        Finset.sum_ite_eq, Finset.mem_univ, ite_true, w, ite_mul, zero_mul, mul_comm (eqAt (fun j => r j.rev) _)]
  rw [foldedRow_eq _ _ _ _ _ _ _ _ he, fold_eq]
  refine Eq.trans (b := ∑ c, w c * lincheckCircuit lagrange S z ρ α β c) ?_ ?_
  · rw [Fin.sum_univ_eq_sum_range fun c =>
        (if c % 64 = e then eqAt (fun j => r j.rev) (c / 64) else 0) * lincheckCircuit lagrange S z ρ α β c,
      S.blocks, sum_range_mul]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [Finset.sum_eq_single_of_mem e (Finset.mem_range.mpr he) fun j hj ne => ?_]
    · rw [ite_eq_left (by omega), show (u * 64 + e) / 64 = u by omega]
    · have := Finset.mem_range.mp hj
      rw [ite_eq_right (by omega), zero_mul]
  · simp only [circuit_at, cells, mul_add, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul, mul_ite, mul_zero,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    refine congrArg₂ (· + ·) (congrArg₂ (· + ·) ?_ ?_) ?_
    · rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun c _ => by
        by_cases h : rowBit (S.rowsA i) c <;> simp [Constraints.A, h, mul_assoc]
    · rw [Finset.sum_comm]; rfl
    · simp only [w, ite_mul, zero_mul, mul_comm β]

/-- **The folded row from the sides' slots is `foldedRow`**, of any constraints whose rows are the sides'. -/
theorem foldedRowSides_eq (lagrange : F → Fin 64 → F) (S : Constraints) (a b : Side) (rowsA : S.rowsA = statementRow S.kLog a)
    (rowsB : S.rowsB = statementRow S.kLog b) (z : F) (ρ : Fin (S.m - 6) → F) (α β : F) (r : Fin (S.kLog - 6) → F) :
    foldedRowSides lagrange S.kLog a b S.pin.val z (S.inner ρ) α β r = foldedRow lagrange S z ρ α β r := by
  refine Vector.ext fun e he => ?_
  rw [foldedRow_get _ _ _ _ _ _ _ _ he, rowsA, rowsB]
  have pin := putCell_foldl (eqAt fun j => r j.rev) β e he [S.pin.val]
  simp only [List.foldl_cons, List.foldl_nil, List.map_singleton, List.sum_singleton] at pin
  simp only [foldedRowSides, pin, Vector.getElem_ofFn, Fin.getElem_fin, sideFold_get S.six _ _ _ _ _ he, Finset.sum_add_distrib, Finset.sum_mul]

end law

end Constructions.FlockTyped.Deployed
