import Definitions.Pous.P2.Cost

/-!
# PoUS scratch: the store is a function of the payload and the primitive

In the ring model the audit game reads, `p2ring` flips no coins of its own, and block `j` of `C` is a function of
the payload's block `j` and the primitive's labeling and block-`j` keys alone, which the responder may ask for
(`RingQry.key`). Nothing in `C` is hidden from a responder that holds `W` and can query the keys: what it lacks is
only the time to take two roots.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous.Problems

open _root_.Pous

variable (B w p b : ℕ) [NeZero B] [NeZero p]

/-- `p2ring` has no coins of its own. -/
theorem p2ring_coins : (p2ring B w p b).Coins = Unit := rfl

/-- **`C` is determined by `(W, ω)`**: any two coin values give the same store. -/
theorem p2ring_store_determined (W : Bits (p2ring B w p b).n) (ω : (ringRO B w p).Ω)
    (c c' : (p2ring B w p b).Coins) : ((p2ring B w p b).enc W ω c).2 = ((p2ring B w p b).enc W ω c').2 := rfl

/-- **Block `j` reads only `W`'s block `j`, the labeling and block `j`'s keys**: two primitives with the same labeling
and the same keys at `j` give the same block `j`. -/
theorem p2ring_block_local (W : Bits (p2ring B w p b).n) (ω ω' : (ringRO B w p).Ω) (j : Fin B)
    (hφ : ω.1 = ω'.1) (hk : ω.2 j = ω'.2 j) (c : (p2ring B w p b).Coins) :
    ((p2ring B w p b).enc W ω c).2 j = ((p2ring B w p b).enc W ω' c).2 j := by
  simp only [p2ring, hφ, hk]

end Verity.Constructions.Pous.Problems
