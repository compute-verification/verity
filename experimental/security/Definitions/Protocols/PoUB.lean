import security.Definitions.Complexity

/-! A fixed family of runs through one deadline. A includes the starting
    state and every other input. R is the ordered incoming payload on
    the chosen link. Z is the required function of the declared data. -/
set_option autoImplicit false
namespace Verity.PoUB
open Security
variable {W Side Target : Type} {n : Nat}

/-- The arrivals suffice with A. Even if the receiver can process them
    for free, any summary that still suffices needs at least b bits.
    The summary can use A too. All functions are common across runs. -/
def Requires (A : W → Side) (R : W → Bits n) (Z : W → Target) (b : Nat) : Prop :=
  ((fun w => (A w, R w)) ⟶[∞,0] Z) ∧
  ∀ k (f : Side → Bits n → Bits k), ((fun w => (A w, f (A w) (R w))) ⟶[∞,0] Z) → b ≤ k

variable {Op : Nat → Type} {I J : Type}

/-- A work lower bound at every import budget. All free inputs, including
    constants if available, must occur in A. -/
def Tradeoff (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (A : W → I → Bool) (Z : W → J → Bool) (L : Nat → Nat) : Prop :=
  ∀ r k, (A ⟶[eval, E, k, r] Z) → L r ≤ k

end Verity.PoUB
