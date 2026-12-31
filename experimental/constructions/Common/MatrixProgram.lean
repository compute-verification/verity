module
public import verity.Layout
public import constructions.Common.Matmul
public import security.Proofs.Dataflow

/- Dot products determine arithmetic. Matrix multiplication adds only wiring
   and two uniform scans. No operand is duplicated in the input interface. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Dataflow.Program
open Constructions.Common (Matrix)
open Layout
universe u
variable {G : Type → Type → Type u} {T : Type}
    {m k n : Nat} (eval : ∀ {X Y}, G X Y → (X → Bool) → Y → Bool)

variable {A B C : Type} [Layout A] [Layout B] [Layout C]

/-- Lift one dot product to a matrix product by selecting each row and column. -/
def matmul (dot : Typed G T ((Fin k → A) × (Fin k → B)) C) :
    Typed G T (Matrix A m k × Matrix B k n) (Matrix C m n) :=
  ((dot.map n).map m).rewire fun (i,j,a) =>
    match a with
    | .inl (l,b) => .inl (i,l,b)
    | .inr (l,b) => .inr (l,j,b)

theorem matmul_correct (dot : Typed G T ((Fin k → A) × (Fin k → B)) C)
    (f : (Fin k → A) → (Fin k → B) → C)
    (correct : ∀ x y, dot.run (m := Id) eval id (encode (x,y)) = encode (f x y))
    (x : Matrix A m k) (y : Matrix B k n) :
    (matmul dot).run (m := Id) eval id (encode (x,y)) =
      encode (Constructions.Common.matmul f x y) := by
  funext ⟨i,j,b⟩
  unfold matmul
  rw [Program.run_rewire, Program.run_map, Program.run_map]
  refine Eq.trans ?_ (congrFun (correct (x i) (fun l => y l j)) b)
  apply congrArg (fun z => dot.run (m := Id) eval id z b)
  funext a
  cases a <;> rfl

end Verity.Dataflow.Program
