module

public import Mathlib.Probability.ProbabilityMassFunction.Constructions
public import Mathlib.Probability.Distributions.Uniform
public import Definitions.Core.Game
import Proofs.Core.Game.Basic

/-!
# Closeness of two distributions

`Close ε P Q`: every event's probabilities under `P` and `Q` differ by at most `ε`, either way (total variation at most
`ε`). A kernel keeps it (`Close.bind`), and so does post-processing (`Close.map`). Two functions of uniform randomness
are `Close` when their events' coin probabilities are (`Close.of_prCoin`), the form the Flock table's zero-knowledge
lemmas are stated in.
-/

@[expose] public section

namespace Veil

open Verity Verity.Game
open scoped ENNReal

/-- `P` and `Q` are within `ε` in total variation: every event's probabilities differ by at most `ε`, either way. -/
def Close {α : Type} (ε : ℝ≥0∞) (P Q : PMF α) : Prop :=
  ∀ E : Set α, P.toOuterMeasure E ≤ Q.toOuterMeasure E + ε ∧ Q.toOuterMeasure E ≤ P.toOuterMeasure E + ε

theorem Close.of_eq {α : Type} {P Q : PMF α} (h : P = Q) : Close 0 P Q := fun E => by simp [h]

theorem toOuterMeasure_le_one {α : Type} (P : PMF α) (E : Set α) : P.toOuterMeasure E ≤ 1 := by
  rw [PMF.toOuterMeasure_apply, ← P.tsum_coe]
  exact ENNReal.tsum_le_tsum fun x => Set.indicator_le_self E P x

/-- One direction of `Close`, through a kernel: an event of `P.bind g` exceeds `Q.bind g`'s by at most what `P`'s
events exceed `Q`'s. -/
theorem bind_le {α β : Type} {ε : ℝ≥0∞} {P Q : PMF α}
    (h : ∀ E, P.toOuterMeasure E ≤ Q.toOuterMeasure E + ε) (g : α → PMF β) (E : Set β) :
    (P.bind g).toOuterMeasure E ≤ (Q.bind g).toOuterMeasure E + ε := by
  classical
  simp only [PMF.toOuterMeasure_bind_apply]
  set A : Set α := {a | Q a < P a}
  have hpt : ∀ a, P a * (g a).toOuterMeasure E ≤
      Q a * (g a).toOuterMeasure E + A.indicator (fun a => P a - Q a) a := by
    intro a
    have hf := toOuterMeasure_le_one (g a) E
    by_cases ha : Q a < P a
    · rw [Set.indicator_of_mem (show a ∈ A from ha)]
      calc P a * (g a).toOuterMeasure E = (Q a + (P a - Q a)) * (g a).toOuterMeasure E := by
              rw [add_tsub_cancel_of_le ha.le]
        _ = Q a * (g a).toOuterMeasure E + (P a - Q a) * (g a).toOuterMeasure E := add_mul _ _ _
        _ ≤ Q a * (g a).toOuterMeasure E + (P a - Q a) := by
              gcongr
              exact mul_le_of_le_one_right zero_le hf
    · rw [Set.indicator_of_notMem (show a ∉ A from ha), add_zero]
      gcongr
      exact not_lt.1 ha
  have hA : ∑' a, A.indicator (fun a => P a - Q a) a ≤ ε := by
    have h1 := h A
    rw [PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply] at h1
    have hsum : ∑' a, A.indicator (fun a => P a - Q a) a + ∑' a, A.indicator Q a = ∑' a, A.indicator P a := by
      rw [← ENNReal.tsum_add]
      refine tsum_congr fun a => ?_
      by_cases ha : a ∈ A
      · simp only [Set.indicator_of_mem ha]
        exact tsub_add_cancel_of_le (le_of_lt ha)
      · simp [Set.indicator_of_notMem ha]
    have hQ : ∑' a, A.indicator Q a ≠ ⊤ := by
      have := toOuterMeasure_le_one Q A
      rw [PMF.toOuterMeasure_apply] at this
      exact ne_top_of_le_ne_top ENNReal.one_ne_top this
    rw [← hsum, add_comm _ ε] at h1
    exact (ENNReal.add_le_add_iff_right hQ).1 h1
  calc ∑' a, P a * (g a).toOuterMeasure E
      ≤ ∑' a, (Q a * (g a).toOuterMeasure E + A.indicator (fun a => P a - Q a) a) := ENNReal.tsum_le_tsum hpt
    _ = ∑' a, Q a * (g a).toOuterMeasure E + ∑' a, A.indicator (fun a => P a - Q a) a := ENNReal.tsum_add
    _ ≤ ∑' a, Q a * (g a).toOuterMeasure E + ε := by gcongr

/-- **A kernel keeps closeness**: `P` and `Q` within `ε` give `P.bind g` and `Q.bind g` within `ε`. -/
theorem Close.bind {α β : Type} {ε : ℝ≥0∞} {P Q : PMF α} (h : Close ε P Q) (g : α → PMF β) :
    Close ε (P.bind g) (Q.bind g) :=
  fun E => ⟨bind_le (fun E => (h E).1) g E, bind_le (fun E => (h E).2) g E⟩

theorem Close.mono {α : Type} {ε ε' : ℝ≥0∞} {P Q : PMF α} (h : Close ε P Q) (hle : ε ≤ ε') : Close ε' P Q :=
  fun E => ⟨(h E).1.trans (add_le_add le_rfl hle), (h E).2.trans (add_le_add le_rfl hle)⟩

/-- **Post-processing keeps closeness.** -/
theorem Close.map {α β : Type} {ε : ℝ≥0∞} {P Q : PMF α} (h : Close ε P Q) (φ : α → β) :
    Close ε (P.map φ) (Q.map φ) := fun E => by
  rw [PMF.toOuterMeasure_map_apply, PMF.toOuterMeasure_map_apply]
  exact h _

/-- An event of a function of uniform randomness, as a coin probability. -/
theorem toOuterMeasure_uniform_map {Ω V : Type} [Fintype Ω] [Nonempty Ω] (f : Ω → V) (E : Set V) :
    ((PMF.uniformOfFintype Ω).map f).toOuterMeasure E = prCoin (fun ω => f ω ∈ E) := by
  classical
  rw [PMF.toOuterMeasure_map_apply, PMF.toOuterMeasure_uniformOfFintype_apply, prCoin_eq_card]
  congr 2
  rw [Fintype.card_subtype]
  rfl

/-- **`Close` from coin probabilities**: two functions of uniform randomness whose events' probabilities are within `ε`
both ways are within `ε` in total variation. -/
theorem Close.of_prCoin {Ω Ω' V : Type} [Fintype Ω] [Nonempty Ω] [Fintype Ω'] [Nonempty Ω'] {f : Ω → V}
    {g : Ω' → V} {ε : ℝ≥0∞}
    (h : ∀ E : V → Prop, prCoin (fun ω => E (f ω)) ≤ prCoin (fun ω => E (g ω)) + ε ∧
      prCoin (fun ω => E (g ω)) ≤ prCoin (fun ω => E (f ω)) + ε) :
    Close ε ((PMF.uniformOfFintype Ω).map f) ((PMF.uniformOfFintype Ω').map g) := fun E => by
  rw [toOuterMeasure_uniform_map, toOuterMeasure_uniform_map]
  exact h (· ∈ E)

end Veil
