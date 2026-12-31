module

public import constructions.FlockTyped.LincheckProduct
public import constructions.FlockTyped.Polynomial

/-! The batched row uses lincheck's dot product and the same linear
combination as every column. Padding belongs only to the polynomial. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Polynomial
open Verity.Circuit Arithmetic
open scoped Program

def rowEquation (k : Nat) : Circuit ((Linear.Tables k).sum (Scalar.sum Pair)) Pair :=
  program (ay,β,t,τ) do
    let lhs ← Linear.product k ay
    let rhs ← mix (β,t,τ)
    return (lhs,rhs)

variable {E : Type} [Zero E] [Add E] [Mul E] {k : Nat}

def rowInputs (a : Fin k → E) (y : List E) : (Linear.Tables k).Pos → E :=
  Sum.elim a (fun i => y.getD i.val 0)

theorem product_padDot (a : Fin k → E) (y : List E) :
    run (Linear.product k) (rowInputs a y) = Linear.scalar (padDot a y) :=
  Linear.product_fin k a (fun i => y.getD i.val 0)

def rowSides (a : Fin k → E) (y : List E) (β t τ : E) :=
  run (rowEquation k) (Sum.elim (rowInputs a y) (Sum.elim (Linear.scalar β) (pairValues (t,τ))))

theorem rowSides_eq (a : Fin k → E) (y : List E) (β t τ : E) :
    rowSides a y β t τ = pairValues (padDot a y,t + β*τ) := by
  unfold rowSides rowEquation run
  refine Program.run_call (product_padDot a y) ?_
  refine Program.run_call (mix_eq β (t,τ)) ?_
  simp only [pairValues,Linear.scalar,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]

end Constructions.FlockTyped.Polynomial
