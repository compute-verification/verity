module

/-! Whether a matrix's columns are independent over GF(2), by elimination: on rows as lists of bits
(`columnsIndependent`), and the same answer computed on rows packed in one number each (`independentColumns`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- **One column's elimination over GF(2)**: none where no row has bit j set; else the rows without it, and every
    other row with it xored with the first, which is dropped. -/
def eliminate (j : Nat) (rows : List (List Bool)) : Option (List (List Bool)) :=
  match rows.filter (·.getD j false) with
  | [] => none
  | p :: ps => some (ps.map (List.zipWith xor p) ++ rows.filter (!·.getD j false))

/-- Whether columns j, …, j + n − 1 of the rows are independent over GF(2): each column has a pivot once those before
    it are eliminated. -/
def columnsIndependent : Nat → Nat → List (List Bool) → Bool
  | _, 0, _ => true
  | j, n + 1, rows => match eliminate j rows with
    | none => false
    | some rest => columnsIndependent (j + 1) n rest

/-- A row's bits as one number, bit j the row's j-th. -/
def packRow (row : List Bool) : Nat := row.foldr (fun b n => 2 * n + b.toNat) 0

theorem packRow_testBit : ∀ (row : List Bool) (j : Nat), (packRow row).testBit j = row.getD j false
  | [], j => by simp [packRow]
  | b :: row, 0 => by cases b <;> simp [packRow, Nat.testBit_zero, Nat.add_mod]
  | b :: row, j + 1 => by
    have ih := packRow_testBit row j
    have half : (2 * packRow row + b.toNat) / 2 = packRow row := by cases b <;> simp <;> omega
    change (2 * packRow row + b.toNat).testBit (j + 1) = _
    rw [Nat.testBit_succ, half, ih]
    simp

theorem packRow_xor (p q : List Bool) (same : p.length = q.length) :
    packRow (List.zipWith xor p q) = packRow p ^^^ packRow q := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_xor, packRow_testBit, packRow_testBit, packRow_testBit]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_zipWith]
  by_cases h : j < p.length
  · simp [List.getElem?_eq_getElem h, List.getElem?_eq_getElem (same ▸ h)]
  · simp [List.getElem?_eq_none (Nat.le_of_not_lt h), List.getElem?_eq_none (same ▸ Nat.le_of_not_lt h)]

/-- `eliminate` on packed rows. -/
def eliminatePacked (j : Nat) (rows : List Nat) : Option (List Nat) :=
  match rows.filter (·.testBit j) with
  | [] => none
  | p :: ps => some (ps.map (p ^^^ ·) ++ rows.filter (!·.testBit j))

/-- `columnsIndependent` on packed rows. -/
def packedIndependent : Nat → Nat → List Nat → Bool
  | _, 0, _ => true
  | j, n + 1, rows => match eliminatePacked j rows with
    | none => false
    | some rest => packedIndependent (j + 1) n rest

/-- On rows of one length, packing them changes no answer. -/
theorem packedIndependent_eq (width : Nat) : ∀ (n j : Nat) (rows : List (List Bool)),
    (∀ row ∈ rows, row.length = width) → packedIndependent j n (rows.map packRow) = columnsIndependent j n rows
  | 0, _, _, _ => rfl
  | n + 1, j, rows, sized => by
    have bit : ((·.testBit j) ∘ packRow) = fun row : List Bool => row.getD j false :=
      funext fun row => packRow_testBit row j
    have not : ((!·.testBit j) ∘ packRow) = fun row : List Bool => !row.getD j false :=
      funext fun row => congrArg _ (packRow_testBit row j)
    rw [packedIndependent, columnsIndependent, eliminatePacked, eliminate, List.filter_map, List.filter_map, bit, not]
    cases pivots : rows.filter (·.getD j false) with
    | nil => rfl
    | cons p ps =>
      have mem : ∀ row ∈ p :: ps, row.length = width := fun row m =>
        sized row (List.mem_filter.mp (pivots ▸ m)).1
      have hp := mem p (by simp)
      have eq : (ps.map packRow).map (packRow p ^^^ ·) = (ps.map (List.zipWith xor p)).map packRow := by
        simp only [List.map_map]
        exact List.map_congr_left fun q m => (packRow_xor p q (hp.trans (mem q (by simp [m])).symm)).symm
      simp only [List.map_cons, eq, ← List.map_append]
      refine packedIndependent_eq width n (j + 1) _ fun row m => ?_
      rcases List.mem_append.mp m with m | m
      · obtain ⟨q, mq, rfl⟩ := List.mem_map.mp m
        simp [hp, mem q (by simp [mq])]
      · exact sized row (List.mem_filter.mp m).1

/-- **`columnsIndependent` from column 0** (`independentColumns_eq`), computed with each row packed in one number where
    all rows have one length. -/
def independentColumns (n : Nat) (rows : List (List Bool)) : Bool :=
  let width := (rows.headD []).length
  if rows.all (·.length == width) then packedIndependent 0 n (rows.map packRow) else columnsIndependent 0 n rows

theorem independentColumns_eq (n : Nat) (rows : List (List Bool)) :
    independentColumns n rows = columnsIndependent 0 n rows := by
  unfold independentColumns
  dsimp only
  split
  · next h => exact packedIndependent_eq _ n 0 rows (by simpa using h)
  · rfl

end Constructions.FlockTyped
