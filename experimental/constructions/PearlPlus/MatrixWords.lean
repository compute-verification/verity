module

public import constructions.PearlPlus.Instance
public import constructions.PearlPlus.Masked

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
  fun i => leftMask c rootB (packRow (A i) (blind i))

def columnNoise (c rootB : Nat) : Matrix UInt16 k n :=
  fun l j => rightMask c rootB j l

/-- Use the full operand identity and row blinds before selecting a tile. -/
def modular (rootB : Nat) (blind : Fin m → Nat) (challenge : Nat) {k n : Nat}
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :=
  multiply (rowNoise challenge rootB A blind) (columnNoise challenge rootB) A B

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

private theorem applyEntries (z : List (Nat × Nat)) (h : z.length = k)
    (a b : Fin k → UInt16)
    (e : ∀ i : Fin z.length, z.get i = ((a (i.cast h)).toNat, (b (i.cast h)).toNat))
    (f : ∀ {d : Nat}, (Fin d → UInt16) → (Fin d → UInt16) → UInt16) :
    f (d := z.length) (fun i => UInt16.ofNat (z.get i).1) (fun i => UInt16.ofNat (z.get i).2) =
      f a b := by
  subst k
  simp only [e, Fin.cast_refl, id_eq, UInt16.ofNat_toNat]

private theorem withEntries_pack (a b : Fin k → UInt16) (u v j : Nat)
    (f : ∀ {d : Nat}, (Fin d → UInt16) → (Fin d → UInt16) → UInt16) :
    withEntries (packRow a u, j, packRow b v) f = f a b := by
  have z : (entries (packRow a u)).zip (entries (packRow b v)) =
      (List.finRange k).map (fun i => ((a i).toNat, (b i).toNat)) := by
    simp only [entries, packRow, List.dropLast_concat, List.zip_eq_zipWith,
      List.zipWith_map_left, List.zipWith_map_right, List.zipWith_self]
  unfold withEntries
  dsimp only
  rw [z]
  refine applyEntries _ (by simp) a b ?_ f
  intro i
  rw [List.get_eq_getElem, List.getElem_map, List.getElem_finRange]
  rfl

/-- Both outputs agree with the scheme at the original row and column indices. -/
theorem modular_words (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (c rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) :
    let L := rowNoise c rootB A blindA
    let R : Matrix UInt16 k n := columnNoise c rootB
    scheme.decodedProduct removeNoise c (packTile I J A B rootB blindA blindB) =
      some (Prod.map words words
        (multiply (rows I L) (cols J R) (rows I A) (cols J B))) := by
  intro L R
  rw [← multiply_tile I J L R A B]
  let x := packTile I J A B rootB blindA blindB
  change some (removeNoise c x (tileWords c x), tileWords c x) = _
  rw [denoises c x (tileWords c x) rfl, multiply_eq]
  simp only [x, packTile, rowsAt_packRows]
  simp only [plain, tileWords, cells, Common.product, packRows, List.flatMap_map,
    List.map_flatMap, List.map_map, Function.comp_def, List.zip_eq_zipWith,
    List.zipWith_map_left, List.zipWith_map_right, List.zipWith_self, withEntries_pack]
  rfl

end Constructions.PearlPlus.Toy
