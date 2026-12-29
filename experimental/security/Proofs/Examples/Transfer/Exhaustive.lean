import security.Proofs.Transfer.Reuse

/-! A finite and potentially enormous check on the declared functions.
Enumerate fixed ways of supplying each slot from an input or from one
of a small number of shared bits. Those bits may vary on every draw. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J Y : Type} {C : CircuitDescription BitOp}
    {r L B num den : Nat}

def possible (X : W → I → Bool) (T : W → J → Bool)
    (wiring : J → I ⊕ Fin r) (w : W) :=
  ∃ b : Bits r, Sum.elim (X w) b ∘ wiring = T w

/-- The maximum probability that fewer than L arbitrary supplied bits,
together with primary wires, suffice. Each wiring is fixed before w. -/
def separated (xs : List W) (X : W → I → Bool) (T : W → J → Bool)
    (L num den : Nat) :=
  ∀ r < L, ∀ wiring : J → I ⊕ Fin r,
    den * hits xs (possible X T wiring) ≤ num * xs.length

end Verity.Transfer

namespace Verity.Transfer
open Verity Program
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool}
    {ws : List W} {L num den : Nat}

theorem hardness (sep : separated ws X T L num den) :
    ComputationalHardness ws X T L num den := by
  rintro E a ⟨C,size,feed,pin,ok⟩ lt
  have small : (used C pin).length < L :=
    Nat.lt_of_le_of_lt (Nat.le_trans (List.length_filter_le _ _) size) lt
  obtain ⟨msg,route,agree⟩ := supply (X := X) (T := T) (C := C) (E := E) feed pin ok
  refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono ws ?_))
    (sep _ small (route ∘ Sum.inr))
  exact fun w hw => ⟨msg w,congrArg (· ∘ Sum.inr) (agree w hw)⟩

end Verity.Transfer
