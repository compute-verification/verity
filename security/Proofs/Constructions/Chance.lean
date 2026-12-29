import Proofs.Core.Game.Tape
import Proofs.Core.Game.Trials

/-!
# The chance of an event, in one form

A Mathlib-free library counts: `Verity.hits` over an explicit list of equally likely outcomes. A statement here is
`Claims.Pr`, the share of a finite type, as a real number. Every conversion between the two, and from a deployed theorem's
`Verity.Game.prCoin` (`Pous.pr`), is in this file; `Pouw.pr` is `Claims.Pr` by definition. The deployed conversions
cited: `Verity.Game.pr_eq_toReal_prCoin`, `Verity.Game.prCoin_eq_ofReal_pr` and `Verity.hits_le_of_pr`.
-/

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
