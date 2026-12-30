module

@[expose] public section

/-! Output tiling preserves the entire dot product. Each arithmetic fixes
its own reduction order and input and output types. -/
set_option autoImplicit false
namespace Constructions.Common

abbrev Matrix (α : Type) (m n : Nat) := Fin m → Fin n → α

variable {α β γ : Type} {m k n r s : Nat}

def matmul (dot : (Fin k → α) → (Fin k → β) → γ)
    (A : Matrix α m k) (B : Matrix β k n) : Matrix γ m n :=
  fun i j => dot (A i) (fun l => B l j)

def rows (I : Fin r → Fin m) (A : Matrix α m k) : Matrix α r k :=
  fun i => A (I i)

def cols (J : Fin s → Fin n) (B : Matrix β k n) : Matrix β k s :=
  fun l j => B l (J j)

def tile (I : Fin r → Fin m) (J : Fin s → Fin n) (C : Matrix γ m n) : Matrix γ r s :=
  rows I (cols J C)

theorem matmul_tile (dot : (Fin k → α) → (Fin k → β) → γ)
    (I : Fin r → Fin m) (J : Fin s → Fin n) (A : Matrix α m k) (B : Matrix β k n) :
    tile I J (matmul dot A B) = matmul dot (rows I A) (cols J B) := rfl

end Constructions.Common
