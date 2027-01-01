module

public import Mathlib.Probability.ProbabilityMassFunction.Constructions
public import Mathlib.Probability.Distributions.Uniform
public import Mathlib.GroupTheory.Index
public import Definitions.Core.Game
import Proofs.Core.Game.Basic

/-!
# Statistical closeness of two distributions, and uniform distributions

`StatClose ε P Q`: every event's probabilities under `P` and `Q` differ by at most `ε`, either way (total variation at
most `ε`). A kernel keeps it (`StatClose.bind`), and so does post-processing (`StatClose.map`). Two functions of
uniform randomness are `StatClose` when their events' coin probabilities are (`StatClose.of_prCoin`). Errors add
along a chain (`StatClose.trans`) and through kernels close at every point (`StatClose.bind_right`).

A bijection of a finite type keeps its uniform distribution (`uniform_map_bijective`), so two functions of a uniform
tape that agree up to an injection of the tape have one distribution (`uniform_map_eq_of_comp`). A uniform pair is
two uniform draws (`uniform_prod`), resampling a coordinate keeps a draw uniform (`uniform_resample`), functions with
proportional fiber counts have one law (`uniform_map_eq_of_card`), and a surjective additive map sends uniform draws
to uniform draws (`uniform_map_addHom`).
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

section Uniform

variable {A Xt V : Type} [Fintype A] [Nonempty A] [Fintype Xt] [Nonempty Xt]

/-- A uniform pair is a uniform first entry, then a uniform second. -/
theorem uniform_prod : (PMF.uniformOfFintype (A × Xt)) =
    (PMF.uniformOfFintype A).bind fun a => (PMF.uniformOfFintype Xt).map (Prod.mk a) := by
  classical
  ext ⟨a0, x0⟩
  rw [PMF.bind_apply, tsum_eq_single a0, PMF.map_apply, tsum_eq_single x0]
  · simp [Fintype.card_prod, ENNReal.mul_inv]
  · intro x hx
    simp [Ne.symm hx]
  · intro a ha
    rw [PMF.map_apply]
    simp [Ne.symm ha]

/-- **Resampling a coordinate keeps a uniform draw uniform**: `subst a x` replaces the coordinate `proj a` of `a` by
`x`. -/
theorem uniform_resample (subst : A → Xt → A) (proj : A → Xt) (h1 : ∀ a, subst a (proj a) = a)
    (h2 : ∀ a x, proj (subst a x) = x) (h3 : ∀ a x x', subst (subst a x) x' = subst a x') :
    ((PMF.uniformOfFintype A).bind fun a => (PMF.uniformOfFintype Xt).map (subst a)) = PMF.uniformOfFintype A := by
  have hφ : Function.Bijective fun p : A × Xt => (subst p.1 p.2, proj p.1) := by
    refine Function.Involutive.bijective fun p => ?_
    simp only [h3, h1, h2]
  have e1 : ((PMF.uniformOfFintype A).bind fun a => (PMF.uniformOfFintype Xt).map (subst a)) =
      ((PMF.uniformOfFintype (A × Xt)).map fun p : A × Xt => (subst p.1 p.2, proj p.1)).map Prod.fst := by
    rw [PMF.map_comp, uniform_prod, PMF.map_bind]
    refine congrArg _ (funext fun a => ?_)
    rw [PMF.map_comp]
    rfl
  rw [e1, uniform_map_bijective _ hφ, uniform_prod, PMF.map_bind]
  have : ∀ a : A, ((PMF.uniformOfFintype Xt).map (Prod.mk a)).map Prod.fst = PMF.pure a := fun a => by
    rw [PMF.map_comp]
    exact PMF.map_const _ a
  simp only [this, PMF.bind_pure]

private theorem uniform_map_mass [DecidableEq V] (k : A → V) (v : V) : (PMF.uniformOfFintype A).map k v =
    (Finset.univ.filter fun ω => k ω = v).card / (Fintype.card A : ENNReal) := by
  rw [PMF.map_apply, tsum_fintype]
  simp only [PMF.uniformOfFintype_apply, eq_comm (a := v)]
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]

/-- Two functions whose fiber counts are proportional to their domains have the same law over uniform draws. -/
theorem uniform_map_eq_of_card [DecidableEq V] {f : A → V} {g : Xt → V}
    (h : ∀ v, (Finset.univ.filter fun a => f a = v).card * Fintype.card Xt =
      (Finset.univ.filter fun x => g x = v).card * Fintype.card A) :
    (PMF.uniformOfFintype A).map f = (PMF.uniformOfFintype Xt).map g := by
  ext v
  rw [uniform_map_mass, uniform_map_mass, ENNReal.div_eq_div_iff (by simp) (by simp) (by simp) (by simp)]
  have h' : Fintype.card Xt * (Finset.univ.filter fun ω => f ω = v).card =
      Fintype.card A * (Finset.univ.filter fun ω => g ω = v).card := by rw [mul_comm, h v, mul_comm]
  exact_mod_cast h'

/-- A surjective additive map of finite groups sends uniform draws to uniform draws. -/
theorem uniform_map_addHom {G H : Type} [AddCommGroup G] [Fintype G] [AddCommGroup H] [Fintype H] (φ : G →+ H)
    (hφ : Function.Surjective φ) : (PMF.uniformOfFintype G).map φ = PMF.uniformOfFintype H := by
  classical
  have hfib : ∀ y : H, (Finset.univ.filter fun a => φ a = y).card = (Finset.univ.filter fun a => φ a = 0).card :=
    fun y => AddMonoidHom.card_fiber_eq_of_mem_range φ (hφ y) (hφ 0)
  have hsum : Fintype.card G = ∑ y : H, (Finset.univ.filter fun a => φ a = y).card := by
    rw [← Finset.card_univ]
    exact Finset.card_eq_sum_card_fiberwise (fun a _ => Finset.mem_univ (φ a))
  have h := uniform_map_eq_of_card (f := fun g => φ g) (g := fun h : H => h) fun v => by
    have h1 : (Finset.univ.filter fun h : H => h = v).card = 1 := Finset.card_eq_one.2 ⟨v, by ext x; simp⟩
    rw [h1, one_mul, hsum, Finset.sum_congr rfl (fun y _ => hfib y), Finset.sum_const, Finset.card_univ, smul_eq_mul,
      hfib v, mul_comm]
  rwa [show (fun h : H => h) = id from rfl, PMF.map_id] at h

end Uniform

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

/-- Matching the fibers gives one relabeling of the entire random tape.
This statement gives no algorithmic bound on finding the permutation. -/
theorem uniform_map_eq_iff_perm {R M : Type} [Fintype R] [Nonempty R] (f g : R → M) :
    (PMF.uniformOfFintype R).map f = (PMF.uniformOfFintype R).map g ↔
      ∃ e : Equiv.Perm R, ∀ r, f r = g (e r) := by
  classical
  constructor
  · intro h
    have cards (m : M) : Fintype.card {r // f r = m} = Fintype.card {r // g r = m} := by
      have eq := congrArg (fun p : PMF M => p m) h
      rw [uniform_map_mass,uniform_map_mass,
        ENNReal.div_eq_div_iff (by simp) (by simp) (by simp) (by simp)] at eq
      rw [Fintype.card_subtype,Fintype.card_subtype]
      apply Nat.eq_of_mul_eq_mul_left (Fintype.card_pos (α := R))
      exact_mod_cast eq
    let lift := fun m => Fintype.equivOfCardEq (cards m)
    refine ⟨(Equiv.sigmaFiberEquiv f).symm.trans
      ((Equiv.sigmaCongrRight lift).trans (Equiv.sigmaFiberEquiv g)),?_⟩
    intro r
    exact (lift (f r) ⟨r,rfl⟩).property.symm
  · rintro ⟨e,h⟩
    exact uniform_map_eq_of_comp f g e e.injective h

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

/-- Charge the probability of exceptional inputs once. The output
may include the input itself and any partial transcript. -/
theorem StatClose.bind_except {α β : Type} {b : ℝ≥0∞} (P : PMF α) {f g : α → PMF β}
    (bad : Set α) (h : ∀ x, x ∉ bad → StatClose b (f x) (g x)) :
    StatClose (b + P.toOuterMeasure bad) (P.bind f) (P.bind g) := fun E => by
  simp only [PMF.toOuterMeasure_bind_apply]
  have key : ∀ f g : α → PMF β, (∀ x, x ∉ bad → (f x).toOuterMeasure E ≤ (g x).toOuterMeasure E + b) →
      ∑' a, P a * (f a).toOuterMeasure E ≤ ∑' a, P a * (g a).toOuterMeasure E + (b + P.toOuterMeasure bad) := by
    intro f g hfg
    calc ∑' a, P a * (f a).toOuterMeasure E
        ≤ ∑' a, (P a * (g a).toOuterMeasure E + (P a * b + bad.indicator P a)) :=
          ENNReal.tsum_le_tsum fun a => by
            by_cases ha : a ∈ bad
            · rw [Set.indicator_of_mem ha]
              exact (show P a * (f a).toOuterMeasure E ≤ P a by simpa using mul_le_mul_right (toOuterMeasure_le_one (f a) E) (P a)).trans
                ((le_add_self).trans le_add_self)
            · rw [Set.indicator_of_notMem ha, add_zero, ← mul_add]
              exact mul_le_mul_right (hfg a ha) _
      _ = ∑' a, P a * (g a).toOuterMeasure E + (b + P.toOuterMeasure bad) := by
          rw [ENNReal.tsum_add, ENNReal.tsum_add, ENNReal.tsum_mul_right, P.tsum_coe, one_mul, PMF.toOuterMeasure_apply]
  exact ⟨key f g fun x hx => (h x hx E).1, key g f fun x hx => (h x hx E).2⟩

/-- Mix conditional errors with the same prior as the two experiments. -/
theorem StatClose.bind_mean {α β : Type} (P : PMF α) {f g : α → PMF β}
    (err : α → ℝ≥0∞) (h : ∀ x, StatClose (err x) (f x) (g x)) :
    StatClose (∑' x, P x * err x) (P.bind f) (P.bind g) := fun E => by
  simp only [PMF.toOuterMeasure_bind_apply, ← ENNReal.tsum_add]
  constructor
  · exact ENNReal.tsum_le_tsum fun x => by rw [← mul_add]; exact mul_le_mul_right (h x E).1 _
  · exact ENNReal.tsum_le_tsum fun x => by rw [← mul_add]; exact mul_le_mul_right (h x E).2 _

/-- **Kernels that are close at every point give close binds**, at the same error. -/
theorem StatClose.bind_right {α β : Type} {b : ℝ≥0∞} (P : PMF α) {f g : α → PMF β}
    (h : ∀ x, StatClose b (f x) (g x)) : StatClose b (P.bind f) (P.bind g) := by
  simpa only [ENNReal.tsum_mul_right, P.tsum_coe, one_mul] using StatClose.bind_mean P (fun _ => b) h

end Verity
