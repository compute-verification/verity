module

public import constructions.FlockTyped.LincheckProgram

/-! Each arithmetic step implements its specification on arbitrary field
elements. These identities need no field laws. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
open Shape (axis batch)

variable {E : Type}

def scalar (x : E) : Scalar.Pos → E := fun _ => x
def pair (x y : E) : Pair.Pos → E := Sum.elim (scalar x) (scalar y)


theorem mulAdd_eq {F : Type} [Zero F] [Add F] [Mul F] (s : F) (xy : F × F) :
    run mulAdd (Sum.elim (scalar s) (pair xy.1 xy.2)) ∘ Sum.inl =
      scalar (s + xy.1 * xy.2) := by
  funext i
  simp only [mulAdd,run,Function.comp_apply,Program.run_let,Program.run_ret,Program.feed]
  simp -index [← run.eq_def,runMul,runAdd,pair,scalar]

attribute [local simp] runMul runAdd scalar
variable [Zero E] [Add E] [Mul E]

theorem advance_eq (claim a b r : E) :
    run advance (Sum.elim (scalar claim) (Sum.elim (pair a b) (scalar r))) =
      pair (update claim (a,b) r) r := by
  funext i
  cases i <;> simp only [advance, update, pair, wires, run, Program.run_let, Program.run_ret, Program.feed] <;> simp -index [← run.eq_def]

theorem keep (x : (Scalar.sum Column).Pos → E) (i : Scalar.Pos) :
    run foldColumn x (.inl i) = x (.inl i) := by
  simp only [foldColumn, run, Program.run_let, Program.run_ret, Program.feed] <;> simp -index [← run.eq_def]

def values (h : Nat) (c z : Nat → E) (i : Nat) : Column.Pos → E :=
  Sum.elim (pair (c i) (c (i+h))) (pair (z i) (z (i+h)))

theorem foldColumn_eq (r : E) (h : Nat) (c z : Nat → E) (i : Nat) (j : Pair.Pos) :
    run foldColumn (Sum.elim (scalar r) (values h c z i)) (.inr j) =
      pair (halveHigh h r c i) (halveHigh h r z i) j := by
  cases j <;> simp only [foldColumn, halve, values, halveHigh, pair, run, Program.run_let, Program.run_ret, Program.feed] <;> simp -index [← run.eq_def]

def summand (h : Nat) (c z : Nat → E) (i : Nat) : Pair.Pos → E :=
  pair (c (i+h) * z (i+h)) ((c i + c (i+h)) * (z i + z (i+h)))

theorem accumulate_eq (h : Nat) (c z : Nat → E) (j : Pair.Pos) (v : Pair.Pos → E) (i : Nat) :
    run accumulate (Sum.elim v (values h c z i)) (.inl j) = summand h c z i j + v j := by
  cases j with
  | inl a | inr a =>
    have ha : a = 0 := Subsingleton.elim _ _
    subst a
    simp only [accumulate, terms, values, summand, pair, run, Program.run_let, Program.run_ret, Program.feed] <;> simp -index [← run.eq_def]
end Constructions.FlockTyped.Linear
