import evidence.Examples.PearlLowered.Graph

/-! The graph and its lowered form are `Useful.f` and `Useful.g` of the toy scheme, on operands of the tile's shape. -/
set_option autoImplicit false
namespace PearlLowered
open Verity Verity.Dataflow Constructions.PearlPlus Constructions.PearlPlus.Toy

variable {m n k : Nat}

/-- m rows of A and n of B, each of k entries and a blind, and n positions. The library reads lists of any length. -/
structure Shaped (m n k : Nat) (x : Operands) : Prop where
  a : x.a.length = m
  b : x.b.length = n
  cols : x.tile.cols.length = n
  rowA : ∀ r ∈ x.a, r.length = k+1
  rowB : ∀ r ∈ x.b, r.length = k+1

/-- The operands on the graph's input wires. -/
def wires (m n k : Nat) (x : Operands) : Input m n k → Nat
  | .root => x.rootB
  | .a i l => ((x.a[i.val]?.getD [])[l.val]?).getD 0
  | .col j => (x.tile.cols[j.val]?).getD 0
  | .b j l => ((x.b[j.val]?.getD [])[l.val]?).getD 0

/-- A tile's outputs in the order of its words. -/
def grid {A : Type} (y : Fin m × Fin n → A) : List A :=
  (List.finRange m).flatMap fun i => (List.finRange n).map fun j => y (i, j)

/-- The cell at a pair of positions, off the input wires. -/
def cell (x : Input m n k → Nat) (p : Fin m × Fin n) : List Nat × Nat × List Nat :=
  (List.ofFn (x ∘ .a p.1), x (.col p.2), List.ofFn (x ∘ .b p.2))

theorem rows_eq {r : Nat} (rows : List (List Nat)) (len : rows.length = r) (each : ∀ v ∈ rows, v.length = k+1) :
    rows = (List.finRange r).map fun i => List.ofFn fun l : Fin (k+1) => ((rows[i.val]?.getD [])[l.val]?).getD 0 := by
  subst len
  refine List.ext_getElem (by simp) fun i h _ => ?_
  have := each _ (List.getElem_mem h)
  exact List.ext_getElem (by simp [this]) fun l h' _ => by simp [h', -List.ofFn_succ]

theorem cells_eq {x : Operands} (s : Shaped m n k x) : cells x = grid (cell (wires m n k x)) := by
  have cols : x.tile.cols = (List.finRange n).map fun j => (x.tile.cols[j.val]?).getD 0 :=
    List.ext_getElem (by simp [s.cols]) fun j h _ => by simp [h]
  unfold cells Verity.Learning.product
  rw [rows_eq x.a s.a s.rowA, rows_eq x.b s.b s.rowB, cols, List.zip_map', List.flatMap_map]
  simp only [List.map_map]
  rfl

theorem map_grid {A B : Type} (h : A → B) (y : Fin m × Fin n → A) : (grid y).map h = grid (h ∘ y) := by
  simp only [grid, List.map_flatMap, List.map_map]
  rfl

theorem toNat_word (s : Nat) : (BitVec.ofNat 16 s).toNat = s % 65536 := BitVec.toNat_ofNat ..

/-- The entries' sum, in the ring. -/
theorem sum_word (h : Nat → Nat × Nat → Nat) (a b : Fin (k+1) → Nat) :
    .ofNat 16 (((entries (List.ofFn a)).zip (entries (List.ofFn b))).mapIdx h).sum =
      sum fun l : Fin k => .ofNat 16 (h l (a l.castSucc, b l.castSucc)) := by
  have list : ((entries (List.ofFn a)).zip (entries (List.ofFn b))).mapIdx h =
      List.ofFn fun l : Fin k => h l (a l.castSucc, b l.castSucc) :=
    List.ext_getElem (by simp [entries, -List.ofFn_succ]) fun l _ _ => by simp [entries, -List.ofFn_succ]
  have hom (xs : List Nat) : BitVec.ofNat 16 xs.sum = (xs.map (BitVec.ofNat 16)).sum := by
    induction xs with
    | nil => rfl
    | cons x xs ih => rw [List.sum_cons, BitVec.ofNat_add, ih]; rfl
  rw [list, hom, List.map_ofFn]
  rfl

/-- A cell of the graph: the inner product, in the ring. -/
theorem evalF_tile (x : Input m n k → Nat) (i : Fin m) (j : Fin n) :
    evalF (tile m n k) x (i, j) =
      .inr (sum fun l : Fin k => .ofNat 16 (x (.a i l.castSucc)) * .ofNat 16 (x (.b j l.castSucc))) := by
  rw [evalF, tile, eval_pipe, eval_cells, eval_load]
  simp only [plain, Function.comp_apply, argsDot, Fin.addCases_left, Fin.addCases_right, Sum.elim_inl, Sum.elim_inr]
  rfl

/-- A cell of the lowered graph: the salted inner product, and what the noise adds. -/
theorem evalG_tile (salt : Nat) (x : Input m n k → Nat) (i : Fin m) (j : Fin n) :
    let ra := List.ofFn (x ∘ .a i)
    let u := fun l : Fin k => BitVec.ofNat 16 (x (.a i l.castSucc))
    let v := fun l : Fin k => BitVec.ofNat 16 (x (.b j l.castSucc))
    let p := fun l : Fin k => BitVec.ofNat 16 (noiseA salt (x .root) ra l)
    let q := fun l : Fin k => BitVec.ofNat 16 (noiseB salt (x .root) (x (.col j)) l)
    evalG (tile m n k) salt x (i, j) =
      .inr ⟨sum fun l => (u l + p l) * (v l + q l), sum fun l => u l * q l + p l * (v l + q l)⟩ := by
  rw [evalG_eq, tile, eval_pipe, eval_cells, eval_load]
  simp only [salted, Function.comp_apply, argsDot, Fin.addCases_left, Fin.addCases_right, Sum.elim_inl, Sum.elim_inr]
  simp only [noised, Salted.wire, Sum.elim_inr, id_eq, Wire.value, BitVec.add_sub_cancel]
  simp only [argsA, argsB, Fin.cases_succ, Fin.cases_zero, Sum.elim_inl]
  simp only [show ∀ w : Word, w - 0 = w from fun w => by grind]
  rfl

/-- **Step 1.** Evaluating the graph is `Useful.f`. -/
theorem f_eq (x : Operands) (s : Shaped m n k x) :
    useful.f x = grid fun p => (evalF (tile m n k) (wires m n k x) p).word.toNat := by
  show (cells x).map plainCell = _
  rw [cells_eq s, map_grid]
  refine congrArg grid (funext fun ⟨i, j⟩ => ?_)
  have := sum_word (k := k) (fun _ p => p.1 * p.2) (wires m n k x ∘ .a i) (wires m n k x ∘ .b j)
  have flat (l : List (Nat × Nat)) : l.mapIdx (fun _ p => p.1 * p.2) = l.map fun p => p.1 * p.2 :=
    List.ext_getElem (by simp) fun _ _ _ => by simp
  simp only [flat, BitVec.ofNat_mul] at this
  rw [evalF_tile, Val.word, Sum.elim_inr, id_eq]
  simp only [Function.comp_apply, plainCell, cell]
  rw [← toNat_word, this]
  rfl

/-- **Step 2, the words T.** The lowered graph's noised words are the scheme's product. -/
theorem words_eq (x : Operands) (s : Shaped m n k x) (salt : Nat) :
    scheme.product salt x.rootB x.shape x.tile x.a x.b =
      some (grid fun p => (evalG (tile m n k) salt (wires m n k x) p).wire.shifted.toNat) := by
  have T : scheme.product salt x.rootB x.shape x.tile x.a x.b = some ((cells x).map fun c =>
      (((entries c.1).zip (entries c.2.2)).mapIdx fun l p =>
        (p.1 + noiseA salt x.rootB c.1 l) * (p.2 + noiseB salt x.rootB c.2.1 l)).sum % 65536) := by
    simp only [cells, Verity.Learning.product, List.map_flatMap, List.map_map]
    rfl
  rw [T, cells_eq s, map_grid]
  refine congrArg (fun y => some (grid y)) (funext fun ⟨i, j⟩ => ?_)
  rw [evalG_tile]
  simp only [← BitVec.ofNat_add, ← BitVec.ofNat_mul]
  simp only [Function.comp_apply, cell]
  rw [← toNat_word, sum_word]
  rfl

/-- **Step 2, what `denoise` removes.** The correction is the library's `noiseCell`. -/
theorem correction_eq (x : Operands) (salt : Nat) (p : Fin m × Fin n) :
    (evalG (tile m n k) salt (wires m n k x) p).wire.correction =
      .ofNat 16 (noiseCell salt x.rootB (cell (wires m n k x) p)) := by
  obtain ⟨i, j⟩ := p
  rw [evalG_tile]
  simp only [← BitVec.ofNat_add, ← BitVec.ofNat_mul]
  simp only [noiseCell, cell]
  rw [sum_word]
  rfl

/-- **Step 2.** The lowered graph's two components are `Useful.g`'s. -/
theorem g_eq (x : Operands) (s : Shaped m n k x) (salt : Nat) :
    let y := evalG (tile m n k) salt (wires m n k x)
    useful.g x salt = some (grid fun p => (y p).wire.value.toNat, grid fun p => (y p).wire.shifted.toNat) := by
  intro y
  have zip {A B C : Type} (h : A → B → C) (u : Fin m × Fin n → A) (v : Fin m × Fin n → B) :
      List.zipWith h (grid u) (grid v) = grid fun p => h (u p) (v p) := by
    have (w : Fin m × Fin n → A × B) : List.zipWith h ((grid w).map (·.1)) ((grid w).map (·.2)) =
        (grid w).map fun p => h p.1 p.2 := by
      rw [List.zipWith_map_left, List.zipWith_map_right, List.zipWith_self]
    have := this fun p => (u p, v p)
    simp only [map_grid] at this
    exact this
  have off (p : Fin m × Fin n) : ((y p).wire.shifted.toNat +
      (65536 - noiseCell salt x.rootB (cell (wires m n k x) p) % 65536)) % 65536 = (y p).wire.value.toNat := by
    rw [Wire.value, correction_eq, BitVec.toNat_sub, toNat_word, Nat.add_comm]
  have first := zip (fun w c => (w + (65536 - noiseCell salt x.rootB c % 65536)) % 65536)
    (fun p => (y p).wire.shifted.toNat) (cell (wires m n k x))
  simp only [off, ← cells_eq s] at first
  unfold Useful.g
  rw [words_eq x s salt]
  exact congrArg (fun u => some (u, _)) first

/-- **Step 3.** The first component is `Useful.f`, by `lower_project`. -/
theorem correct (x : Operands) (s : Shaped m n k x) (salt : Nat) :
    (useful.g x salt).map (·.1) = some (useful.f x) := by
  have lifted := fun p => congrFun (lowered_correct (tile m n k) salt (wires m n k x)) p
  have f := f_eq x s
  simp only [← lifted, Function.comp_apply, word_proj] at f
  rw [g_eq x s]
  exact congrArg some f.symm

end PearlLowered
