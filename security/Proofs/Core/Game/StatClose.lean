module

public import Mathlib.Probability.ProbabilityMassFunction.Constructions
public import Mathlib.Probability.Distributions.Uniform
public import Definitions.Core.Game
import Proofs.Core.Game.Basic

/-!
# Statistical closeness of two distributions, and uniform distributions

`StatClose ε P Q`: every event's probabilities under `P` and `Q` differ by at most `ε`, either way (total variation at
most `ε`). A kernel keeps it (`StatClose.bind`), and so does post-processing (`StatClose.map`). Two functions of
uniform randomness are `StatClose` when their events' coin probabilities are (`StatClose.of_prCoin`). Errors add
along a chain (`StatClose.trans`) and through kernels close at every point (`StatClose.bind_right`).

A bijection of a finite type keeps its uniform distribution (`uniform_map_bijective`), so two functions of a uniform
tape that agree up to an injection of the tape have one distribution (`uniform_map_eq_of_comp`).
-/

@[expose] public section

namespace Verity

open Verity.Game
open scoped ENNReal

/-- A bijection of a finite type keeps the uniform distribution. -/
theorem uniform_map_bijective {α : Type} [Fintype α] [Nonempty α] (e : α → α) (he : Function.Bijective e) :
    (PMF.uniformOfFintype α).map e = PMF.uniformOfFintype α := by
  classical
  set E := Equiv.ofBijective e he
  ext b
  rw [PMF.map_apply, tsum_eq_single (E.symm b)]
  · have hb : e (E.symm b) = b := E.apply_symm_apply b
    simp [hb]
  · intro a ha
    have : b ≠ e a := fun hb => ha (by
      rw [hb]
      exact (E.symm_apply_apply a).symm)
    simp [this]

/-- Binds that agree on the support are equal. -/
theorem bind_congr_support {α β : Type} (p : PMF α) {f g : α → PMF β} (h : ∀ a ∈ p.support, f a = g a) :
    p.bind f = p.bind g := by
  ext b
  simp only [PMF.bind_apply]
  refine tsum_congr fun a => ?_
  by_cases ha : a ∈ p.support
  · rw [h a ha]
  · rw [(PMF.apply_eq_zero_iff p a).2 ha, zero_mul, zero_mul]

/-- Two views that are one function of a uniform tape up to a bijection of the tape have the same distribution. -/
theorem uniform_map_eq_of_comp {α V : Type} [Fintype α] [Nonempty α] (real sim : α → V) (e : α → α)
    (he : Function.Injective e) (h : ∀ t, real t = sim (e t)) :
    (PMF.uniformOfFintype α).map real = (PMF.uniformOfFintype α).map sim := by
  rw [show real = sim ∘ e from funext h, ← PMF.map_comp,
    uniform_map_bijective e (Finite.injective_iff_bijective.1 he)]

/-- `P` and `Q` are within `ε` in total variation: every event's probabilities differ by at most `ε`, either way. -/
def StatClose {α : Type} (ε : ℝ≥0∞) (P Q : PMF α) : Prop :=
  ∀ E : Set α, P.toOuterMeasure E ≤ Q.toOuterMeasure E + ε ∧ Q.toOuterMeasure E ≤ P.toOuterMeasure E + ε

theorem toOuterMeasure_le_one {α : Type} (P : PMF α) (E : Set α) : P.toOuterMeasure E ≤ 1 := by
  rw [PMF.toOuterMeasure_apply, ← P.tsum_coe]
  exact ENNReal.tsum_le_tsum fun x => Set.indicator_le_self E P x

/-- One direction of `StatClose`, through a kernel: an event of `P.bind g` exceeds `Q.bind g`'s by at most what `P`'s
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
theorem StatClose.bind {α β : Type} {ε : ℝ≥0∞} {P Q : PMF α} (h : StatClose ε P Q) (g : α → PMF β) :
    StatClose ε (P.bind g) (Q.bind g) :=
  fun E => ⟨bind_le (fun E => (h E).1) g E, bind_le (fun E => (h E).2) g E⟩

theorem StatClose.mono {α : Type} {ε ε' : ℝ≥0∞} {P Q : PMF α} (h : StatClose ε P Q) (hle : ε ≤ ε') : StatClose ε' P Q :=
  fun E => ⟨(h E).1.trans (add_le_add le_rfl hle), (h E).2.trans (add_le_add le_rfl hle)⟩

/-- **Post-processing keeps closeness.** -/
theorem StatClose.map {α β : Type} {ε : ℝ≥0∞} {P Q : PMF α} (h : StatClose ε P Q) (φ : α → β) :
    StatClose ε (P.map φ) (Q.map φ) := fun E => by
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

/-- **`StatClose` from coin probabilities**: two functions of uniform randomness whose events' probabilities are within `ε`
both ways are within `ε` in total variation. -/
theorem StatClose.of_prCoin {Ω Ω' V : Type} [Fintype Ω] [Nonempty Ω] [Fintype Ω'] [Nonempty Ω'] {f : Ω → V}
    {g : Ω' → V} {ε : ℝ≥0∞}
    (h : ∀ E : V → Prop, prCoin (fun ω => E (f ω)) ≤ prCoin (fun ω => E (g ω)) + ε ∧
      prCoin (fun ω => E (g ω)) ≤ prCoin (fun ω => E (f ω)) + ε) :
    StatClose ε ((PMF.uniformOfFintype Ω).map f) ((PMF.uniformOfFintype Ω').map g) := fun E => by
  rw [toOuterMeasure_uniform_map, toOuterMeasure_uniform_map]
  exact h (· ∈ E)

theorem StatClose.refl {α : Type} (P : PMF α) : StatClose 0 P P := fun E => by simp

/-- **The triangle inequality**: errors add. -/
theorem StatClose.trans {α : Type} {a b : ℝ≥0∞} {P Q R : PMF α} (h₁ : StatClose a P Q) (h₂ : StatClose b Q R) :
    StatClose (a + b) P R := fun E =>
  ⟨calc P.toOuterMeasure E ≤ Q.toOuterMeasure E + a := (h₁ E).1
      _ ≤ R.toOuterMeasure E + b + a := by gcongr; exact (h₂ E).1
      _ = R.toOuterMeasure E + (a + b) := by rw [add_assoc, add_comm b a],
    calc R.toOuterMeasure E ≤ Q.toOuterMeasure E + b := (h₂ E).2
      _ ≤ P.toOuterMeasure E + a + b := by gcongr; exact (h₁ E).2
      _ = P.toOuterMeasure E + (a + b) := add_assoc _ _ _⟩

/-- **Kernels that are close at every point give close binds**, at the same error. -/
theorem StatClose.bind_right {α β : Type} {b : ℝ≥0∞} (P : PMF α) {f g : α → PMF β}
    (h : ∀ x, StatClose b (f x) (g x)) : StatClose b (P.bind f) (P.bind g) := fun E => by
  simp only [PMF.toOuterMeasure_bind_apply]
  have key : ∀ f g : α → PMF β, (∀ x, (f x).toOuterMeasure E ≤ (g x).toOuterMeasure E + b) →
      ∑' a, P a * (f a).toOuterMeasure E ≤ ∑' a, P a * (g a).toOuterMeasure E + b := by
    intro f g hfg
    calc ∑' a, P a * (f a).toOuterMeasure E
        ≤ ∑' a, (P a * (g a).toOuterMeasure E + P a * b) :=
          ENNReal.tsum_le_tsum fun a => by rw [← mul_add]; gcongr; exact hfg a
      _ = ∑' a, P a * (g a).toOuterMeasure E + b := by
          rw [ENNReal.tsum_add, ENNReal.tsum_mul_right, P.tsum_coe, one_mul]
  exact ⟨key f g fun x => (h x E).1, key g f fun x => (h x E).2⟩

end Verity
