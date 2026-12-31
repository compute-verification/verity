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

/-- The checked word and its correction use the same row and column masks. -/
def maskedDot (l r a b : Fin k → UInt16) : UInt16 :=
  dot (fun i => a i + l i) (fun i => b i + r i)

def correction (l r a b : Fin k → UInt16) : UInt16 :=
  dot a r + dot l (fun i => b i + r i)

theorem unmask (l r a b : Fin k → UInt16) :
    maskedDot l r a b - correction l r a b = dot a b := by
  suffices h : maskedDot l r a b = dot a b + correction l r a b by
    rw [h, UInt16.add_sub_cancel]
  unfold maskedDot correction dot
  induction List.finRange k with
  | nil => rfl
  | cons i is ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    grind

/-- The two outputs, pointwise. A tile retains the full reduction dimension. -/
def values (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) : Matrix UInt16 m n × Matrix UInt16 m n :=
  (matmul dot A B, fun i j => maskedDot (L i) (fun t => R t j) (A i) (fun t => B t j))

end Constructions.PearlPlus.Modular
