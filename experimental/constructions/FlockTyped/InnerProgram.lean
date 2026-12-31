module

public import constructions.FlockTyped.LincheckProduct
public import constructions.FlockTyped.OpeningVerifier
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

open Shape (axis prod batch)

/-- Y enters the program once, highest degree first. The row reads its first k
low-degree coefficients. The column checks use the whole polynomial. -/
def unpad {k n : Nat} (h : k ≤ n) : Circuit (Coefficients n) (axis k) :=
  .ret (.ofFn fun i => ((i.castLE h).rev,0))

def innerEquations {k n : Nat} (h : k ≤ n) (q : Nat) :
    Circuit ((axis k).sum (Pair.sum (batch q ((Coefficients n).sum Scalar) Query)))
      (Pair.sum (prod (axis q) Pair)) :=
  program (a,tτ,(y,β),qs) do
    let z ← unpad h y
    let row ← rowEquation k ((a,z),β,tτ)
    let cols ← equations n q ((y,β),qs)
    return (row,cols)

theorem unpad_eq (y : List E) (h : k ≤ y.reverse.length) :
    run (unpad h) (coefficients y) = fun i => y.getD i.val 0 := by
  funext i
  have hi : i.val < y.length := by simpa using Nat.lt_of_lt_of_le i.isLt h
  simp only [unpad,run,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn,
    coefficients,List.get_eq_getElem,List.getElem_reverse,Fin.val_rev,Fin.val_castLE]
  rw [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,Option.getD_some]
  congr 1
  simp only [List.length_reverse]
  omega

theorem innerEquations_eq (point : Nat → E) (a : Fin k → E) (y : List E)
    (h : k ≤ y.reverse.length) (β t τ : E) (qs : List (Nat × E × E)) :
    run (innerEquations h qs.length)
      (Sum.elim a (Sum.elim (pairValues (t,τ)) (equationInputs point y β qs))) =
      Sum.elim (pairValues (padDot a y,t + β*τ))
        (fun (i,j) => pairValues (codeAt y (point (qs.get i).1),(qs.get i).2.1 + β*(qs.get i).2.2) j) := by
  have row := rowSides_eq a y β t τ
  unfold rowSides rowInputs Linear.scalar at row
  have cols := funext fun i : Fin qs.length × Pair.Pos => equations_eq point y β qs i.1 i.2
  unfold innerEquations run
  unfold equationInputs
  simp only [Shape.batch]
  refine Program.run_call (unpad_eq y h) ?_
  refine Program.run_call row ?_
  refine Program.run_call cols ?_
  simp only [Program.run_ret,Program.inputs_pair,Program.inputs_left,Program.inputs_right,
    Program.inputs_id,Sum.elim_inl,Sum.elim_inr]

/-- Consume the outputs together. Keeping the effect abstract prevents
the compiler from repeating the entire scan at each output position. -/
@[noinline, nospecialize] def collect {M : Type → Type} [Monad M] {I O : Shape} {A : Type}
    (p : Circuit I O) (x : I.Pos → E) (read : (O.Pos → E) → A) : M A := do
  let out ← Program.runGates Arithmetic.eval (fun _ => false) p x
  return read out

theorem collect_eq {I O : Shape} {A : Type} (p : Circuit I O) (x : I.Pos → E) (read : (O.Pos → E) → A) :
    collect (M := Id) p x read = read (run p x) := by
  rw [Arithmetic.run,Program.run_eq_evaluate]
  rfl

/-- A single program supplies the entire inner equation list when Y
contains all row coefficients. This includes any values at those positions. -/
def innerSides (point : Nat → E) (a : Fin k → E) (y : List E)
    (h : k ≤ y.reverse.length) (β t τ : E) (qs : List (Nat × E × E)) : List (E × E) :=
  let p := innerEquations h qs.length
  collect (M := Id) ((reload p).getD p)
    (Sum.elim a (Sum.elim (pairValues (t,τ)) (equationInputs point y β qs))) fun out =>
  (out (.inl (.inl 0)),out (.inl (.inr 0))) ::
    List.ofFn fun i : Fin qs.length => (out (.inr (i,.inl 0)),out (.inr (i,.inr 0)))

theorem innerSides_eq (point : Nat → E) (a : Fin k → E) (y : List E)
    (h : k ≤ y.reverse.length) (β t τ : E) (qs : List (Nat × E × E)) :
    innerSides point a y h β t τ qs =
      (padDot a y,t + β*τ) :: qs.map fun (i,u,v) => (codeAt y (point i),u + β*v) := by
  simp only [innerSides,reload,Program.deserialize_serialize,Option.getD_some]
  rw [collect_eq,innerEquations_eq point a y h β t τ qs]
  simp only [Sum.elim_inl,Sum.elim_inr,pairValues]
  congr 1
  apply List.ext_getElem <;> simp

end Constructions.FlockTyped.Polynomial
