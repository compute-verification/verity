module

public import constructions.Common.Matmul

/-! Integer multiplication in the Pearl+ reference example, modulo 2^16. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus.Modular
open Common

variable {m k n r s : Nat}

def dot (a b : Fin k → UInt16) : UInt16 :=
  ((List.finRange k).map fun l => a l * b l).sum

-- Pointwise arithmetic, local to this module.
local instance instAddMatrixUInt16 : Add (Matrix UInt16 m n) := ⟨fun A B i j => A i j + B i j⟩
local instance instSubMatrixUInt16 : Sub (Matrix UInt16 m n) := ⟨fun A B i j => A i j - B i j⟩

/-- L and R are the noise matrices. Both outputs use the same noisy product T. -/
def noisyMatmul (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) : Matrix UInt16 m n × Matrix UInt16 m n :=
  let B' := B + R
  let T := matmul dot (A + L) B'
  (T - (matmul dot A R + matmul dot L B'), T)

theorem noisyMatmul_correct (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    (noisyMatmul L R A B).1 = matmul dot A B := by
  funext i j
  have h : matmul dot (A + L) (B + R) i j =
      matmul dot A B i j + (matmul dot A R i j + matmul dot L (B + R) i j) := by
    unfold matmul dot
    induction List.finRange k with
    | nil => rfl
    | cons l ls ih =>
      simp only [List.map_cons, List.sum_cons]
      have a : (A + L) i l = A i l + L i l := rfl
      have b : (B + R) l j = B l j + R l j := rfl
      rw [a, b, ih]
      grind
  change matmul dot (A + L) (B + R) i j - (matmul dot A R i j + matmul dot L (B + R) i j) = _
  rw [h, UInt16.add_sub_cancel]

/-- Selecting the same rows and columns of the noise preserves both outputs. -/
theorem noisyMatmul_tile (I : Fin r → Fin m) (J : Fin s → Fin n)
    (L : Matrix UInt16 m k) (R : Matrix UInt16 k n) (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    Prod.map (tile I J) (tile I J) (noisyMatmul L R A B) =
      noisyMatmul (rows I L) (cols J R) (rows I A) (cols J B) := rfl

end Constructions.PearlPlus.Modular
