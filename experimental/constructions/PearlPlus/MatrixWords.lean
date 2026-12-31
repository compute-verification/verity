module

public import constructions.PearlPlus.Instance
public import constructions.PearlPlus.Masked
public import verity.protocols.Composition

/-! The reference scheme stores rows of A and columns of B, each with a final
blind word. The typed calculation uses the same global column numbers. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Constructions.PearlPlus.Modular
open Verity.Dataflow Layout
open Common (Matrix)
variable {m k n : Nat}

-- These are arithmetic specifications. No gate cost is assigned to a dot.
def product : Typed (Rounds.LocalFn Bool) String
    (Matrix UInt16 m k × Matrix UInt16 k n × Matrix UInt16 m k × Matrix UInt16 k n)
    (Matrix UInt16 m n × Matrix UInt16 m n) :=
  masked (.prim (lift (fun p : UInt16 × UInt16 => p.1 + p.2)))
    (.prim (lift (fun p : UInt16 × UInt16 => p.1 - p.2)))
    (.annotate "dot" (.prim (lift (Function.uncurry (@dot k)))))

theorem product_eq (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    product.run (m := Id) (fun op => op) id (encode (L,R,A,B)) = encode (values L R A B) := by
  unfold product
  apply masked_eq
  · exact fun x y => lift_encode (fun p : UInt16 × UInt16 => p.1 + p.2) (x,y)
  · exact fun x y => lift_encode (fun p : UInt16 × UInt16 => p.1 - p.2) (x,y)
  · exact fun x y => lift_encode (Function.uncurry (@dot k)) (x,y)

def multiply (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) : Matrix UInt16 m n × Matrix UInt16 m n :=
  decode (product.run (m := Id) (fun op => op) id (encode (L,R,A,B)))

/-- Evaluate whole words when only the values are needed. Inspecting or
    interpreting the graph directly still uses the individual bit wires. -/
@[csimp] theorem multiply_eq : @multiply = @values := by
  funext m k n L R A B
  rw [multiply, product_eq, decode_encode]

theorem multiply_correct (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    (multiply L R A B).1 = Common.matmul dot A B := by
  rw [multiply_eq]
  rfl

theorem multiply_tile {r s : Nat} (I : Fin r → Fin m) (J : Fin s → Fin n)
    (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    Prod.map (Common.tile I J) (Common.tile I J) (multiply L R A B) =
      multiply (Common.rows I L) (Common.cols J R) (Common.rows I A) (Common.cols J B) := by
  rw [multiply_eq]
  rfl

end Constructions.PearlPlus.Modular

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

theorem plain_words (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) :
    plain (packTile I J A B rootB blindA blindB) =
      words (tile I J (matmul dot A B)) := by
  simp only [packTile, rowsAt_packRows]
  simp only [plain, cells, Common.product, packRows, words,
    List.flatMap_map, List.map_flatMap, List.map_map, Function.comp_def,
    List.zip_eq_zipWith, List.zipWith_map_left, List.zipWith_map_right,
    List.zipWith_self, withEntries_pack]
  rfl

private theorem noisy_words (I : Fin r → Fin m) (J : Fin s → Fin n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n)
    (c rootB : Nat) (blindA : Fin m → Nat) (blindB : Fin n → Nat) :
    let x := packTile I J A B rootB blindA blindB
    let T := (modular rootB blindA c A B).2
    tileWords c x = some (words (tile I J T)) := by
  simp only [packTile, rowsAt_packRows]
  simp only [tileWords, cells, Common.product, packRows, words, List.flatMap_map, List.map_flatMap,
    List.map_map, Function.comp_def, List.zip_eq_zipWith, List.zipWith_map_left,
    List.zipWith_map_right, List.zipWith_self, withEntries_pack, modular, multiply_eq]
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
  let T : scheme.Product := words (tile I J (multiply L R A B).2)
  have h : scheme.product c x = some T :=
    noisy_words I J A B c rootB blindA blindB
  change scheme.decodedProduct removeNoise c x = _
  unfold Scheme.decodedProduct
  rw [h, Option.map_some, denoises c x T h]
  unfold x
  rw [plain_words]
  simp only [Prod.map, multiply_correct]
  rfl

end Constructions.PearlPlus.Toy
