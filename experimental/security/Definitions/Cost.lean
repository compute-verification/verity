module

public import security.Definitions.Transfer

/-! Gate minima and their ratios. All costs in one comparison use the
same available inputs and domain. A reference size and a budget enter
only the ratios that need them. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer

/-- The minimum is attained. An impossible function has no minimum. -/
structure MinSize {W I J : Type} (X : W → I → Bool) (f : W → J → Bool)
    (n : Nat) (E : W → Prop := fun _ => True) : Prop where
  fits : Size X f n E
  least : ∀ a, Size X f a E → n ≤ a

/-! Write F, G and J for the minima for f, g and their joint output.
D is the declared gate count, B the available gate budget.
Interpret each ratio only for positive denominators. -/

/-- Extra gates beyond the optimum for f, allowing arbitrary sharing. -/
def marginal (F J : Nat) := J - F

/-- γ, the fraction of standalone target cost saved by sharing. -/
def shareability (F G J : Nat) : Rat := 1 - (marginal F J : Rat) / G

/-- ρ, the joint cost relative to the standalone target cost. -/
def multiplier (G J : Nat) : Rat := (J : Rat) / G

/-- β, the minimum declared function cost relative to the reference size. -/
def relativeCost (F D : Nat) : Rat := (F : Rat) / D

/-- α, the fraction of the budget declared. -/
def declaredFraction (D B : Nat) : Rat := (D : Rat) / B

end Verity.Transfer
