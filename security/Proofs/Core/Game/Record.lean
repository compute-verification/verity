module
public import Proofs.Core.Game.StatClose

/-! Prediction from independent observations. A fresh score exceeds
all n previous scores only when it is the unique maximum. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
open scoped ENNReal

variable {Ω : Type} [Fintype Ω] [Nonempty Ω]

/-- No assumption on the distribution of scores or on ties. -/
theorem uniform_record (n : Nat) (score : Ω → Nat) :
    (PMF.uniformOfFintype ((Fin n → Ω) × Ω)).toOuterMeasure
      {z | ∀ i, score (z.1 i) < score z.2} ≤ ((n : ℝ≥0∞) + 1)⁻¹ := by
  classical
  let E : Set ((Fin n → Ω) × Ω) := {z | ∀ i, score (z.1 i) < score z.2}
  let cons := Fin.consEquiv (fun _ : Fin (n+1) => Ω)
  let pack := fun (z : E) (i : Fin (n+1)) =>
    cons (z.val.2,z.val.1) ∘ Equiv.swap i 0
  have top (z : E) (i j : Fin (n+1)) (ne : j ≠ i) :
      score (pack z i j) < score (pack z i i) := by
    have h : Equiv.swap i 0 j ≠ 0 := by
      intro eq
      apply ne
      exact (Equiv.swap i 0).injective (eq.trans (Equiv.swap_apply_left i 0).symm)
    simp only [pack,Function.comp_apply,Equiv.swap_apply_left]
    generalize Equiv.swap i 0 j = k at h ⊢
    cases k using Fin.cases with
    | zero => exact False.elim (h rfl)
    | succ k => exact z.property k
  have inj : Function.Injective (fun z : E × Fin (n+1) => pack z.1 z.2) := by
    rintro ⟨x,i⟩ ⟨y,j⟩ h
    change pack x i = pack y j at h
    have same : i = j := by
      by_contra ne
      have a := top x i j (Ne.symm ne)
      rw [h] at a
      exact (Nat.lt_asymm a (top y j i ne))
    subst j
    have eq := cons.injective (Function.Surjective.injective_comp_right
      (Equiv.swap i 0).surjective h)
    exact Prod.ext (Subtype.ext (Prod.ext (congrArg Prod.snd eq) (congrArg Prod.fst eq))) rfl
  have count := Fintype.card_le_of_injective _ inj
  rw [Fintype.card_prod, Fintype.card_fin, ← Fintype.card_congr cons,
    Fintype.card_prod, Nat.mul_comm (Fintype.card Ω), ← Fintype.card_prod] at count
  change (PMF.uniformOfFintype _).toOuterMeasure E ≤ _
  rw [PMF.toOuterMeasure_uniformOfFintype_apply, ← one_div,
    ENNReal.div_le_iff (by simp [Fintype.card_ne_zero]) (ENNReal.natCast_ne_top _),
    div_eq_mul_inv,one_mul, mul_comm _ (↑(Fintype.card ((Fin n → Ω) × Ω)) : ℝ≥0∞), ← div_eq_mul_inv,
    ENNReal.le_div_iff_mul_le (Or.inl (by simp)) (Or.inl (by simp))]
  exact_mod_cast count

/-- A strict record requires all earlier samples to have missed the
maximum. Ties at the maximum count as successes, even at score zero. -/
noncomputable def recordRisk (n : Nat) (score : Ω → Nat) :=
  min (((n : ℝ≥0∞) + 1)⁻¹)
    ((PMF.uniformOfFintype Ω).toOuterMeasure {x | ∃ y, score x < score y} ^ n)

theorem uniform_record_risk (n : Nat) (score : Ω → Nat) :
    (PMF.uniformOfFintype ((Fin n → Ω) × Ω)).toOuterMeasure
      {z | ∀ i, score (z.1 i) < score z.2} ≤ recordRisk n score := by
  classical
  refine le_min (uniform_record n score) ?_
  let E : Set ((Fin n → Ω) × Ω) := {z | ∀ i, score (z.1 i) < score z.2}
  let B : Set Ω := {x | ∃ y, score x < score y}
  let pack := fun z : E => ((fun i : Fin n => (⟨z.val.1 i,z.val.2,z.property i⟩ : B)),z.val.2)
  have inj : Function.Injective pack := by
    intro x y h
    exact Subtype.ext (Prod.ext (funext fun i =>
      congrArg Subtype.val (congrFun (congrArg Prod.fst h) i)) (show (pack x).2 = (pack y).2 from congrArg Prod.snd h))
  have count := Fintype.card_le_of_injective _ inj
  rw [Fintype.card_prod,Fintype.card_fun,Fintype.card_fin] at count
  change (PMF.uniformOfFintype _).toOuterMeasure E ≤ (PMF.uniformOfFintype Ω).toOuterMeasure B ^ n
  rw [PMF.toOuterMeasure_uniformOfFintype_apply,PMF.toOuterMeasure_uniformOfFintype_apply,
    Fintype.card_prod,Fintype.card_fun,Fintype.card_fin,
    div_eq_mul_inv,div_eq_mul_inv,mul_pow,← ENNReal.inv_pow,← div_eq_mul_inv,← div_eq_mul_inv,
    ENNReal.div_le_iff (by simp [Fintype.card_ne_zero]) (ENNReal.natCast_ne_top _),Nat.cast_mul,Nat.cast_pow,
    ← mul_assoc,ENNReal.div_mul_cancel (by simp [Fintype.card_ne_zero]) (by simp)]
  exact_mod_cast count

/-- Compare each of n independent samples with one further sample.
The n tests can be dependent because they share that last sample. -/
theorem uniform_any_pair (n : Nat) (bad : Set (Ω × Ω)) :
    (PMF.uniformOfFintype ((Fin n → Ω) × Ω)).toOuterMeasure
      {z | ∃ i, (z.1 i,z.2) ∈ bad} ≤ n * (PMF.uniformOfFintype (Ω × Ω)).toOuterMeasure bad := by
  let P := PMF.uniformOfFintype ((Fin n → Ω) × Ω)
  let pick := fun (i : Fin n) (z : (Fin n → Ω) × Ω) => (z.1 i,z.2)
  have single (i : Fin n) : P.map (pick i) = PMF.uniformOfFintype (Ω × Ω) := by
    let replace := fun (z : (Fin n → Ω) × Ω) (u : Ω × Ω) => (Function.update z.1 i u.1,u.2)
    have read (z u) : pick i (replace z u) = u := by simp [pick,replace]
    have fresh := uniform_resample replace (pick i) (fun z => by simp [replace,pick]) read
      (fun z u v => by simp [replace,Function.update_idem])
    rw [show P = _ from fresh.symm,PMF.map_bind]
    simp only [PMF.map_comp,Function.comp_def,read,show (fun u : Ω × Ω => u) = id from rfl,
      PMF.map_id,PMF.bind_const]
  have h := MeasureTheory.measure_iUnion_fintype_le P.toOuterMeasure (fun i => pick i ⁻¹' bad)
  simp only [← PMF.toOuterMeasure_map_apply,single,Finset.sum_const,Finset.card_univ,
    Fintype.card_fin,nsmul_eq_mul] at h
  refine le_trans (MeasureTheory.OuterMeasure.mono _ ?_) h
  rintro z ⟨i,hi⟩
  exact Set.mem_iUnion.mpr ⟨i,hi⟩

/-- Charge the prediction error measured on public reference runs. Only
the success bit has to transfer for each fixed prediction. -/
theorem StatClose.predict {X S : Type} [Fintype S] [Nonempty S] {δ ε : ℝ≥0∞}
    (real : Ω → X) (predict : S → Ω → X) (simulate : S → PMF X)
    (hit ref : S → Ω → Bool)
    (close : ∀ s, StatClose δ ((PMF.uniformOfFintype Ω).map (hit s))
      ((PMF.uniformOfFintype Ω).map (ref s)))
    (agree : ∀ s r, hit s r → real r = predict s r)
    (fixed : ∀ s, StatClose ε ((PMF.uniformOfFintype Ω).map (predict s)) (simulate s)) :
    let miss := (PMF.uniformOfFintype (S × Ω)).toOuterMeasure {z | ¬ ref z.1 z.2}
    StatClose (miss + δ + ε)
      ((PMF.uniformOfFintype Ω).map real) ((PMF.uniformOfFintype S).bind simulate) := by
  intro miss
  refine StatClose.trans ?_ (StatClose.bind_right _ fixed)
  let P := PMF.uniformOfFintype (S × Ω)
  have transfer : StatClose δ (P.map (Function.uncurry hit)) (P.map (Function.uncurry ref)) := by
    rw [show P = _ from uniform_prod,PMF.map_bind,PMF.map_bind]
    apply StatClose.bind_right
    intro s
    rw [PMF.map_comp,PMF.map_comp]
    exact close s
  have prob := (transfer {b | ¬ b}).1
  rw [PMF.toOuterMeasure_map_apply,PMF.toOuterMeasure_map_apply] at prob
  let bad : Set (S × Ω) := {z | ¬ hit z.1 z.2}
  have h : StatClose (0 + P.toOuterMeasure bad)
      (P.map fun z => real z.2) (P.map fun z => predict z.1 z.2) := by
    unfold PMF.map
    apply StatClose.bind_except
    rintro ⟨s,r⟩ ok
    dsimp only [Function.comp_def]
    rw [agree s r (Classical.byContradiction ok)]
    exact StatClose.refl _
  rw [zero_add] at h
  have bound := h.mono (show P.toOuterMeasure bad ≤ miss + δ from prob)
  simp only [P,uniform_prod,PMF.map_bind,PMF.map_comp,Function.comp_def,PMF.bind_const] at bound
  exact bound

end Verity
