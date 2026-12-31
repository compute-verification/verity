module

public import Proofs.Constructions.FlockTyped.Counts.Draws
public import Proofs.Core.Game.Basic

/-! Apply a uniform probability estimate to any list of distinct draws. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Game Constructions.Common
open scoped ENNReal

/-- A count over a list without repeats, read through an injective map, is at most the count over the type. -/
theorem hits_le_card {W K : Type} [Fintype K] (φ : W → K) (inj : Function.Injective φ) (l : List W) (nodup : l.Nodup)
    (P : K → Prop) [DecidablePred P] : hits l (fun e => P (φ e)) ≤ (Finset.univ.filter P).card := by
  classical
  rw [← hits_map φ l P]
  have nd : (l.map φ).Nodup := nodup.map inj
  unfold hits
  rw [List.countP_eq_length_filter, ← List.toFinset_card_of_nodup (nd.filter _)]
  exact Finset.card_le_card fun x hx => by simp_all

theorem hits_of_prCoin {K : Type} [Fintype K] [Nonempty K] (elements : List K)
    (nodup : elements.Nodup) {P : K → Prop} {n : ℕ}
    (bound : prCoin P ≤ (n : ℝ≥0∞) / Fintype.card K) : hits elements P ≤ n := by
  classical
  rw [prCoin_eq_card] at bound
  have positive : 0 < Fintype.card K := Fintype.card_pos
  have h := ENNReal.toReal_mono (ENNReal.div_ne_top (by simp) (by positivity)) bound
  simp only [ENNReal.toReal_div, ENNReal.toReal_natCast] at h
  refine (hits_le_card id Function.injective_id elements nodup P).trans ?_
  exact_mod_cast (div_le_div_iff_of_pos_right (by positivity : (0 : ℝ) < Fintype.card K)).mp h

end Constructions.FlockTyped
