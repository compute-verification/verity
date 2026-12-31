module

public import constructions.Common.Program
public import constructions.Common.MatrixProgram
public import constructions.PearlPlus.Matmul

/-! Local arithmetic after the challenge has determined both masks. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus.Modular
open Verity.Dataflow
open scoped Verity.Dataflow.Named
open Layout (encode decode lift lift_encode decode_encode)
open Common (Matrix)

universe u
variable {G : Type → Type → Type u} {Tag : Type} {m k n : Nat}
local infixr:25 " ⟶ " => Typed G Tag

/-- The same noisy product feeds the correction and the response. -/
def masked (add sub : (UInt16 × UInt16) ⟶ UInt16)
    (inner : ((Fin k → UInt16) × (Fin k → UInt16)) ⟶ UInt16) :
    (Matrix UInt16 m k × Matrix UInt16 k n × Matrix UInt16 m k × Matrix UInt16 k n) ⟶
      (Matrix UInt16 m n × Matrix UInt16 m n) :=
  program (L, R, A, B) do
    let A' ← Program.zipMatrix add (A, L)
    let B' ← Program.zipMatrix add (B, R)
    let T ← Program.matmul inner (A', B')
    let AR ← Program.matmul inner (A, R)
    let LB ← Program.matmul inner (L, B')
    let correction ← Program.zipMatrix add (AR, LB)
    let Y ← Program.zipMatrix sub (T, correction)
    return (Y, T)

theorem masked_eq (eval : ∀ {I O}, G I O → (I → Bool) → O → Bool)
    (add sub : (UInt16 × UInt16) ⟶ UInt16)
    (inner : ((Fin k → UInt16) × (Fin k → UInt16)) ⟶ UInt16)
    (ha : ∀ x y, add.run (m := Id) eval id (encode (x,y)) = encode (x + y))
    (hs : ∀ x y, sub.run (m := Id) eval id (encode (x,y)) = encode (x - y))
    (hd : ∀ x y, inner.run (m := Id) eval id (encode (x,y)) = encode (dot x y))
    (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    (masked add sub inner).run (m := Id) eval id (encode (L,R,A,B)) =
      encode (values L R A B) := by
  let addM := fun {r s} => Program.zipMatrix_correct (m := r) (n := s) eval add (· + ·) ha
  let mulM := Program.matmul_correct (m := m) (n := n) eval inner dot hd
  let A' := fun i j => A i j + L i j
  let B' := fun i j => B i j + R i j
  let T := Common.matmul dot A' B'
  let AR := Common.matmul dot A R
  let LB := Common.matmul dot L B'
  unfold masked
  refine Program.run_call (addM A L) ?_
  refine Program.run_call (addM B R) ?_
  refine Program.run_call (mulM A' B') ?_
  refine Program.run_call (mulM A R) ?_
  refine Program.run_call (mulM L B') ?_
  refine Program.run_call (addM AR LB) ?_
  refine Program.run_call (Program.zipMatrix_correct eval sub (· - ·) hs T (fun i j => AR i j + LB i j)) ?_
  have recover : (fun i j => T i j - (AR i j + LB i j)) = Common.matmul dot A B := by
    funext i j
    exact unmask (L i) (fun t => R t j) (A i) (fun t => B t j)
  rw [recover]
  funext i
  cases i <;> rfl

/-! The reference arithmetic uses word operations on the same wires. -/

-- These are arithmetic specifications. No gate cost is assigned to a dot.
def product : Typed (LocalFn Bool) String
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
