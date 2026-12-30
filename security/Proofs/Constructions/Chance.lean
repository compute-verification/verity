module

public import Proofs.Core.Game.Tape
public import Proofs.Core.Game.Trials

/-!
# The chance of an event, in one form

A Mathlib-free library counts: `Verity.hits` over an explicit list of equally likely outcomes. A statement here is
`Claims.Pr`, the share of a finite type, as a real number. Every conversion between the two, and from a deployed theorem's
`Verity.Game.prCoin` (`Pous.pr`), is in this file; `Pouw.pr` is `Claims.Pr` by definition. The deployed conversions
cited: `Verity.Game.pr_eq_toReal_prCoin`, `Verity.Game.prCoin_eq_ofReal_pr` and `Verity.hits_le_of_pr`.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Chance

open scoped ENNReal

variable {C : Type}

/-- **A count's share is the chance over the list's positions**, repeated outcomes counted as often as they stand. -/
theorem share_eq_pr (outcomes : List C) (event : C → Prop) :
    (hits outcomes event : ℝ) / outcomes.length = Claims.Pr fun i : Fin outcomes.length => event outcomes[i] := by
  classical
  unfold Claims.Pr Claims.prUniform hits
  rw [Fintype.card_fin]
  congr 2
  conv_lhs => rw [← List.ofFn_getElem (xs := outcomes), List.ofFn_eq_map, List.countP_map, List.countP_eq_length_filter]
  simp only [Finset.card, Finset.filter_val, Fin.univ_def, Multiset.filter_coe, Multiset.coe_card]
  congr

open Classical in
/-- The count over the numbers below `n` is the number of them the event holds at. -/
theorem hits_range (n : ℕ) (event : ℕ → Prop) : hits (List.range n) event = ((Finset.range n).filter event).card := by
  unfold hits
  rw [List.countP_eq_length_filter]
  simp only [Finset.card, Finset.filter_val, Finset.range_val, Multiset.range, Multiset.filter_coe, Multiset.coe_card]

/-- **A count over every number of `k` digits in base `b` is the chance over uniform digits**, times the numbers there are. -/
theorem hits_digits (b k : ℕ) (event : ℕ → Prop) :
    (hits (List.range (b ^ k)) event : ℝ) =
      Claims.Pr (fun digits : Fin k → Fin b => event (finFunctionFinEquiv digits).val) * (b ^ k : ℕ) := by
  classical
  have card : Fintype.card (Fin k → Fin b) = b ^ k := by rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]
  rcases eq_or_ne (b ^ k) 0 with none | some
  · simp [none, hits]
  · rw [hits_eq_card (e := fun digits : Fin k → Fin b => (finFunctionFinEquiv digits).val)
      (fun a b h => finFunctionFinEquiv.injective (Fin.ext h))
      (fun digits => List.mem_range.2 (finFunctionFinEquiv digits).isLt) (by rw [List.length_range, card])]
    unfold Claims.Pr Claims.prUniform
    rw [card, div_mul_cancel₀ _ (Nat.cast_ne_zero.2 some)]

variable [Fintype C]

/-- A uniform coin's probability is finite. -/
theorem prCoin_ne_top (event : C → Prop) : Game.prCoin event ≠ ⊤ := by
  rcases isEmpty_or_nonempty C with none | some
  · simp [Game.prCoin, Game.avg]
  · rw [Game.prCoin_eq_ofReal_pr]
    exact ENNReal.ofReal_ne_top

/-- **A deployed bound on `prCoin` by two finite terms is the bound on the chance by their real values.** -/
theorem pr_le_of_prCoin {event : C → Prop} {a b : ℝ≥0∞} (ha : a ≠ ⊤) (hb : b ≠ ⊤) (bound : Game.prCoin event ≤ a + b) :
    Claims.Pr event ≤ a.toReal + b.toReal := by
  rw [Game.pr_eq_toReal_prCoin, ← ENNReal.toReal_add ha hb]
  exact ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨ha, hb⟩) bound

end Verity.Constructions.Chance
