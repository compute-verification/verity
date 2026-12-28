import Definitions.Pous.P2.Cost
import Mathlib.Tactic.Ring

/-!
# PoUS scratch: the missing implication, as a statement (no proof)

Three objects stay apart: the encoded memory `C = enc W ω` (a function of the payload and the primitive), the state
`σ` the prover retains before the address (any `S` bits, any function of the payload and the primitive), and what it
computes or receives by the deadline (a `(D, Q, L)`-bounded ring-model program, and `c` bits from outside that may
depend on the address).
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous.Problems

open _root_.Pous
open scoped ENNReal

/-- **One fresh address, arbitrary retained state, bounded computation and bounded incoming data.** For the payload `W`,
every retained state `pre ω` of `S` bits, every outside helper sending `c` bits that may depend on the primitive and the
address, and every responder whose program on each state, address and help is `(D, Q, L)`-bounded: a uniform primitive
and a uniform address `i` give the correct block `C i` with probability at most `ε`. -/
def FreshAddressSpace (N w p b : ℕ) [NeZero N] [NeZero p] (S c D Q L : ℕ) (ε : ℝ≥0∞) : Prop :=
  ∀ (W : Bits (p2ring N w p b).n) (pre : (ringRO N w p).Ω → Bits S)
    (help : (ringRO N w p).Ω → Fin N → Bits c)
    (resp : Bits S → Fin N → Bits c → OracleAlgorithm (ringRO N w p) (Bits w)),
    (∀ σ i h, OracleAlgorithm.RingBounded D Q L (resp σ i h)) →
      pr (fun x : (ringRO N w p).Ω × Fin N =>
          (resp (pre x.1) x.2 (help x.1 x.2)).run ((ringRO N w p).answer x.1) =
            ((p2ring N w p b).enc W x.1 ()).2 x.2) ≤ ε

/-- **The conjecture in that form at the registered width and prime**: every `N` from `2^19` to `2^25`, a per-address
floor `p₀`, and incoming data charged at its width at every address (`S + N·c ≤ ⌊ρ·N·w⌋`, `ρ = 18/19`). -/
def FreshAddressConjecture (p₀ : ℝ≥0∞) (D Q L : ℕ) : Prop :=
  ∀ (N : ℕ) [NeZero N], 2 ^ 19 ≤ N → N ≤ 2 ^ 25 → ∀ S c : ℕ, S + N * c ≤ N * 16448 * 18 / 19 →
    FreshAddressSpace N 16448 (2 ^ 16448 - 21065) 16432 S c D Q L (1 - p₀)

/-- **Core's count on a family of one encoded memory is vacuous**: `Verity.Accounting.storage`'s right side at
`|family| = 1` is at least `m + 1`, the number of addresses, whatever the charge `k`. -/
theorem singleton_family_vacuous (m e q k : ℕ) (he : e ≤ m) :
    m + 1 ≤ (m + 1 - (e + 1)) * 1 + (e + 1) * (2 ^ k * ((m + 1) * q + 1) ^ e) := by
  have h1 : 1 ≤ 2 ^ k * ((m + 1) * q + 1) ^ e := Nat.mul_pos (Nat.pow_pos (by norm_num)) (Nat.pow_pos (by omega))
  have h2 : e + 1 ≤ (e + 1) * (2 ^ k * ((m + 1) * q + 1) ^ e) := Nat.le_mul_of_pos_right _ h1
  omega

end Verity.Constructions.Pous.Problems
