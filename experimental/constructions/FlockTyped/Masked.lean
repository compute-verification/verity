module

public import constructions.FlockTyped.Zerocheck

/-! Numbers behind pads. The verifier holds each number it received as an expression affine in the k pads, and every check
of the library runs on such forms as on numbers. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- c + Σ_j a_j·h_j in the pads h. -/
structure Affine (E : Type) (k : Nat) where
  const : E
  coeff : Fin k → E

variable {E : Type} {k : Nat}

instance instAddAffine [Add E] : Add (Affine E k) := ⟨fun a b => ⟨a.const + b.const, fun j => a.coeff j + b.coeff j⟩⟩
instance instHMulAffineOfMul [Mul E] : HMul (Affine E k) E (Affine E k) := ⟨fun a e => ⟨a.const * e, fun j => a.coeff j * e⟩⟩
instance instZeroAffine [Zero E] : Zero (Affine E k) := ⟨⟨0, fun _ => 0⟩⟩
instance instHAddAffineOfAdd [Add E] : HAdd (Affine E k) E (Affine E k) := ⟨fun a e => ⟨a.const + e, a.coeff⟩⟩

/-- Masked, a phase's check holds each sent number as its form in the pads. -/
instance instSentAffineOfAddOfMulOfZero [Add E] [Mul E] [Zero E] : Sent E (Affine E k) :=
  { toAdd := inferInstance, toHAdd := inferInstance, toHMul := inferInstance, zero := 0 }

/-- The expression's value at the pads h. -/
def Affine.eval [Add E] [Mul E] [Zero E] (a : Affine E k) (h : Fin k → E) : E :=
  a.const + (List.finRange k).foldr (fun j s => a.coeff j * h j + s) 0

/-- A number y received at pad j, held as y + h_j: in characteristic 2, y less its pad. -/
def Affine.received [Zero E] [OfNat E 1] (y : E) (j : Fin k) : Affine E k := ⟨y, fun i => if i = j then 1 else 0⟩

/-- The form with its coefficients in a table. -/
def Affine.tabulate (a : Affine E k) : Affine E k :=
  let table := Vector.ofFn a.coeff
  ⟨a.const, fun j => table[j]⟩

theorem Affine.tabulate_eq (a : Affine E k) : a.tabulate = a := by
  obtain ⟨c, f⟩ := a
  simp only [Affine.tabulate, Affine.mk.injEq, true_and]
  funext j
  simp

/-- Both words with their coefficients in tables: what the lane rounds on forms keep (`lanes`). -/
def Wide.tabulate (v : Wide (Affine E k)) : Wide (Affine E k) := ⟨v.c0.tabulate, v.c1.tabulate⟩

theorem Wide.tabulate_eq (v : Wide (Affine E k)) : v.tabulate = v := by
  simp only [Wide.tabulate, Affine.tabulate_eq]

theorem Wide.tabulate_id : (Wide.tabulate : Wide (Affine E k) → Wide (Affine E k)) = id := funext Wide.tabulate_eq

/-! ## Forms the masked checks add -/
section forms
variable [Add E] [Mul E] [Zero E] [OfNat E 1]

/-- A number sent in the clear, as a form in the pads: its constant alone. -/
def Affine.clear (y : E) : Affine E k := ⟨y, fun _ => 0⟩

/-- **The product row**: the equation that a product's claim is a·b, where a and b are numbers each received at one pad,
    a = a' + h_a and b = b' + h_b, written as the form a'b' + a'·h_b + b'·h_a + h_ab with h_ab the pad at `jab`. -/
def Product.row (jab : Fin k) (p : Product (Affine E k)) : Equation (Affine E k) :=
  (p.claim, ⟨p.a.const * p.b.const, fun i => p.a.const * p.b.coeff i + p.b.const * p.a.coeff i + if i = jab then 1 else 0⟩)

end forms

/-- **One equation routed through a number y sent in between**: its right side is y, and y is its left side. -/
def through {A : Type} (y : A) (e : Equation A) : Equation A × Equation A := ((e.2, y), (e.1, y))

end Constructions.FlockTyped
