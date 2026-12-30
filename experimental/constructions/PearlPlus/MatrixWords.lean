module

public import constructions.PearlPlus.Matmul
public import constructions.PearlPlus.Instance

/-! The reference scheme stores rows of A and columns of B, each with a final
blind word. The typed calculation uses the same global column numbers. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Constructions.PearlPlus.Toy
open Common Modular

variable {m k n r s : Nat}

def words (C : Matrix UInt16 m n) : List Nat :=
  (List.finRange m).flatMap fun i => (List.finRange n).map fun j => (C i j).toNat

private def packRow (v : Fin k → UInt16) (blind : Nat) : List Nat :=
  ((List.finRange k).map fun l => (v l).toNat) ++ [blind]

def packRows (A : Matrix UInt16 m k) (blind : Fin m → Nat) : List (List Nat) :=
  (List.finRange m).map fun i => packRow (A i) (blind i)

def rowNoise (c rootB : Nat) (A : Matrix UInt16 m k) (blind : Fin m → Nat) : Matrix UInt16 m k :=
  fun i l => UInt16.ofNat (noiseA c rootB (packRow (A i) (blind i)) l)

def columnNoise (c rootB : Nat) : Matrix UInt16 k n :=
  fun l j => UInt16.ofNat (noiseB c rootB j l)

/-- Use the full operand identity and row blinds before selecting a tile. -/
def modular (rootB : Nat) (blind : Fin m → Nat) (challenge : Nat) {k n : Nat}
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :=
  noisyMatmul (rowNoise challenge rootB A blind) (columnNoise challenge rootB) A B

/-- This is the only conversion from a rectangular selection to the protocol's operands.
    The caller supplies the root of the full right operand. -/
def packTile (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) : Operands :=
  let g : Tile := ⟨(List.finRange r).map (Fin.val ∘ I), (List.finRange s).map (Fin.val ∘ J)⟩
  ⟨rootB, [m, n, k], g, rowsAt (packRows A blindA) g.rows, rowsAt (packRows (flip B) blindB) g.cols⟩

private theorem rowsAt_packRows (I : Fin r → Fin m) (A : Matrix UInt16 m k) (blind : Fin m → Nat) :
    rowsAt (packRows A blind) ((List.finRange r).map (Fin.val ∘ I)) =
      packRows (rows I A) (blind ∘ I) := by
  simp only [rowsAt, packRows, List.map_map, Function.comp_def]
  apply List.map_congr_left
  intro i _
  rw [List.getElem?_map, List.getElem?_eq_getElem (by simp), List.getElem_finRange]
  rfl

private theorem sum_words (xs : List Nat) :
    xs.sum % 65536 = (xs.map UInt16.ofNat).sum.toNat := by
  have h : UInt16.ofNat xs.sum = (xs.map UInt16.ofNat).sum := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp only [List.sum_cons, List.map_cons, UInt16.ofNat_add, ih]
  rw [← h, UInt16.toNat_ofNat']

private theorem mapIdx_finRange {α β : Type} (v : Fin k → α) (f : Nat → α → β) :
    ((List.finRange k).map v).mapIdx f =
      (List.finRange k).map fun l => f l.val (v l) := by
  apply List.ext_getElem (by simp)
  intro i hi hj
  simp only [List.getElem_mapIdx, List.getElem_map, List.getElem_finRange]
  rfl

theorem plain_words (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) :
    plain (packTile I J A B rootB blindA blindB) =
      words (tile I J (matmul dot A B)) := by
  simp only [packTile, rowsAt_packRows]
  simp only [plain, cells, Common.product, packRows, words,
    List.flatMap_map, List.map_flatMap, List.map_map, Function.comp_def,
    List.zip_eq_zipWith, List.zipWith_map_left, List.zipWith_map_right,
    List.zipWith_self, plainCell, entries, packRow, List.dropLast_concat,
    sum_words, UInt16.ofNat_mul, UInt16.ofNat_toNat]
  rfl

private theorem noisy_words (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (c rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) :
    let x := packTile I J A B rootB blindA blindB
    let T := (modular rootB blindA c A B).2
    tileWords c x = some (words (tile I J T)) := by
  simp only [packTile, rowsAt_packRows]
  simp only [tileWords, packRows, words, List.flatMap_map,
    List.map_map, Function.comp_def, List.zip_eq_zipWith, List.zipWith_map_left,
    List.zipWith_map_right, List.zipWith_self, entries, packRow, List.dropLast_concat,
    mapIdx_finRange, sum_words, UInt16.ofNat_mul, UInt16.ofNat_add, UInt16.ofNat_toNat]
  rfl

/-- Both outputs agree with the scheme at the original row and column indices. -/
theorem modular_words (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (c rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) :
    let L := rowNoise c rootB A blindA
    let R : Matrix UInt16 k n := columnNoise c rootB
    scheme.decodedProduct removeNoise c (packTile I J A B rootB blindA blindB) =
      some (Prod.map words words
        (noisyMatmul (rows I L) (cols J R) (rows I A) (cols J B))) := by
  intro L R
  rw [← noisyMatmul_tile I J L R A B]
  let x := packTile I J A B rootB blindA blindB
  let T : scheme.Product := words (tile I J (noisyMatmul L R A B).2)
  have h : scheme.product c x = some T :=
    noisy_words I J A B c rootB blindA blindB
  change scheme.decodedProduct removeNoise c x = _
  unfold Scheme.decodedProduct
  rw [h, Option.map_some, denoises c x T h]
  unfold x
  rw [plain_words]
  simp only [Prod.map, noisyMatmul_correct]
  rfl

end Constructions.PearlPlus.Toy
