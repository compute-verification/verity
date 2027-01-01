module
public import Proofs.Core.Game.StatClose

/-! Bounded rejection sampling for an adaptive choice among finitely many
possibilities. Each covered observation determines exactly one index.
The rejected samples are private to the simulator. -/

@[expose] public section
set_option autoImplicit false
namespace Verity
open scoped ENNReal

variable {I X : Type} [Fintype I] [Nonempty I] [DecidableEq I]

/-- At most n independent trials. Failure after the last trial returns
the public fallback. A successful trial always returns its own value. -/
noncomputable def retry (trial : PMF (Option X)) (fallback : X) : Nat → PMF X
  | 0 => PMF.pure fallback
  | n+1 => trial.bind (Option.elim · (retry trial fallback n) PMF.pure)

local notation "chance" => (Fintype.card I : ℝ≥0∞)⁻¹
local notation "guess" => PMF.uniformOfFintype I

private theorem guess_split (i : I) (f : I → ℝ≥0∞) (u v : ℝ≥0∞)
    (hit : f i = u) (miss : ∀ j, j ≠ i → f j = v) :
    ∑' j, guess j * f j = chance * u + (1 - chance) * v := by
  have wt : ∑ j ∈ Finset.univ.erase i, guess j = 1 - chance := by
    have total := (guess).tsum_coe
    rw [tsum_fintype,← Finset.sum_erase_add _ _ (Finset.mem_univ i),PMF.uniformOfFintype_apply] at total
    rw [← total,ENNReal.add_sub_cancel_right (ENNReal.inv_ne_top.mpr (Nat.cast_ne_zero.mpr Fintype.card_ne_zero))]
  rw [tsum_fintype,← Finset.add_sum_erase _ _ (Finset.mem_univ i),hit,PMF.uniformOfFintype_apply,
    ← wt,Finset.sum_mul]
  congr 1
  exact Finset.sum_congr rfl fun j hj => by rw [miss j (Finset.mem_erase.mp hj).1]

private theorem retry_step (P Q : PMF X) (pick : X → I) (keep : X → Bool) (E : Set X) :
    let ideal := (guess).bind fun i => P.map fun x => if i = pick x ∧ keep x then some x else none
    (ideal.bind (Option.elim · Q PMF.pure)).toOuterMeasure E =
      chance * (P.bind fun x => if keep x then PMF.pure x else Q).toOuterMeasure E +
        (1 - chance) * Q.toOuterMeasure E := by
  intro ideal
  let hit := fun x => if keep x then PMF.pure x else Q
  have eq : ideal.bind (Option.elim · Q PMF.pure) =
      P.bind fun x => (guess).bind fun i => if i = pick x then hit x else Q := by
    unfold ideal
    rw [PMF.bind_bind, PMF.bind_comm P guess (fun x i => if i = pick x then hit x else Q)]
    apply congrArg (PMF.bind guess)
    funext i
    rw [PMF.bind_map]
    apply congrArg (PMF.bind P)
    funext x
    dsimp only [Function.comp_apply]
    by_cases same : i = pick x <;> cases h : keep x <;> simp [same,h,hit]
  rw [eq,PMF.toOuterMeasure_bind_apply]
  have step (x : X) :
      ((guess).bind fun i => if i = pick x then hit x else Q).toOuterMeasure E =
        chance * (hit x).toOuterMeasure E + (1 - chance) * Q.toOuterMeasure E := by
    rw [PMF.toOuterMeasure_bind_apply]
    exact guess_split (pick x) _ _ _ (by simp) (fun j h => by simp [h])
  simp only [step,mul_add,ENNReal.tsum_add]
  simp_rw [mul_left_comm (P _) chance]
  rw [ENNReal.tsum_mul_left,ENNReal.tsum_mul_right,P.tsum_coe,one_mul,
    ← PMF.toOuterMeasure_bind_apply]

/-- If one uniformly guessed index is right for each covered observation,
a simulator can retry with fresh randomness. The geometric tail is the
chance that all ideal guesses failed. The simulation error is charged
at most once per index. Uncovered probability is charged just once. -/
theorem StatClose.retry {ε η : ℝ≥0∞} (P : PMF X) (pick : X → I) (keep : X → Bool)
    (miss : P.toOuterMeasure {x | ¬ keep x} ≤ η)
    (attempt : I → PMF (Option X))
    (close : ∀ i, StatClose ε (P.map fun x => if i = pick x ∧ keep x then some x else none) (attempt i))
    (fallback : X) (n : Nat) :
    StatClose ((1 - chance) ^ n + (η + Fintype.card I * ε)) P
      (Verity.retry ((guess).bind attempt) fallback n) := by
  have weight : chance ≤ 1 := by
    let i : I := Classical.arbitrary I
    rw [← PMF.uniformOfFintype_apply i, ← PMF.toOuterMeasure_apply_singleton]
    exact toOuterMeasure_le_one _ _
  have weights := add_tsub_cancel_of_le weight
  have split (x : ℝ≥0∞) : chance * x + (1 - chance) * x = x := by
    rw [← add_mul,weights,one_mul]
  induction n with
  | zero =>
    intro E
    rw [pow_zero]
    exact ⟨(toOuterMeasure_le_one _ _).trans (le_self_add.trans le_add_self),
      (toOuterMeasure_le_one _ _).trans (le_self_add.trans le_add_self)⟩
  | succ n ih =>
    let Q := Verity.retry ((guess).bind attempt) fallback n
    let err := (1 - chance) ^ n + (η + Fintype.card I * ε)
    have next := (StatClose.bind_right (guess) close).bind (Option.elim · Q PMF.pure)
    have covered : StatClose η P (P.bind fun x => if keep x then PMF.pure x else Q) := by
      have ok : StatClose (0 + P.toOuterMeasure {x | ¬ keep x}) (P.bind PMF.pure)
          (P.bind fun x => if keep x then PMF.pure x else Q) := by
        apply StatClose.bind_except
        intro x h
        have hx : keep x := Classical.byContradiction h
        rw [ite_eq_left hx]
        exact StatClose.refl _
      rw [PMF.bind_pure,zero_add] at ok
      exact ok.mono miss
    have eq : chance * η + (1 - chance) * err + ε =
        (1 - chance) ^ (n+1) + (η + Fintype.card I * ε) := by
      have one : chance * (Fintype.card I * ε) = ε := by
        rw [← mul_assoc, ENNReal.inv_mul_cancel (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)
          (ENNReal.natCast_ne_top _),one_mul]
      have pay : chance * η + ε = chance * (η + Fintype.card I * ε) := by rw [mul_add,one]
      unfold err
      rw [add_right_comm, pay, mul_add (1 - chance), pow_succ',add_left_comm,split]
    rw [← eq]
    refine StatClose.trans ?_ next
    intro E
    rw [retry_step]
    have h : P.toOuterMeasure E ≤ Q.toOuterMeasure E + err := (ih E).1
    have h' : Q.toOuterMeasure E ≤ P.toOuterMeasure E + err := (ih E).2
    constructor
    · have step := add_le_add (mul_le_mul_right (covered E).1 chance) (mul_le_mul_right h (1 - chance))
      rwa [split,mul_add,mul_add,add_add_add_comm] at step
    · have step := add_le_add (mul_le_mul_right (covered E).2 chance) (mul_le_mul_right h' (1 - chance))
      rwa [mul_add,mul_add,add_add_add_comm,split] at step

/-! One side of a fair choice runs a trial, the other tests an independent
event of probability d. Ignore inconclusive draws. A trial success returns
its result, a hit on the other side consumes one retry. -/
namespace Race

noncomputable def mass (p : PMF (Option X)) (E : Set X) : ℝ≥0∞ :=
  p.toOuterMeasure (some '' E)

noncomputable def weight (p : PMF (Option X)) (d : ℝ≥0∞) : Option X → ℝ≥0∞
  | none => d
  | some x => p (some x)

private theorem total (p : PMF (Option X)) (d : ℝ≥0∞) :
    ∑' o, weight p d o = d + mass p Set.univ := by
  classical
  rw [mass, PMF.toOuterMeasure_apply]
  have split : weight p d = fun o =>
      (if o = none then d else 0) + (some '' Set.univ).indicator p o := by
    funext o
    cases o <;> simp [weight,Set.indicator]
  rw [split, ENNReal.tsum_add, tsum_ite_eq]

/-- Conditional law of the first decisive draw. The zero-mass branch
is unreachable when the event was sampled from the reference law. -/
noncomputable def draw (p : PMF (Option X)) (d : ℝ≥0∞) : PMF (Option X) := by
  classical
  exact if h : (∑' o, weight p d o) ≠ 0 ∧ (∑' o, weight p d o) ≠ ⊤ then
    PMF.normalize _ h.1 h.2 else PMF.pure none

private theorem scale (p : PMF (Option X)) {d : ℝ≥0∞} (hd : d ≤ 1) (o : Option X) :
    (d + mass p Set.univ) * draw p d o = weight p d o := by
  rw [← total]
  have fin : (∑' a, weight p d a) ≠ ⊤ := by
    rw [total]
    exact ENNReal.add_ne_top.mpr ⟨ne_top_of_le_ne_top ENNReal.one_ne_top hd,
      ne_top_of_le_ne_top ENNReal.one_ne_top (toOuterMeasure_le_one _ _)⟩
  by_cases h : (∑' a, weight p d a) = 0
  · have le := ENNReal.le_tsum (f := weight p d) o
    rw [h] at le
    rw [h,zero_mul,nonpos_iff_eq_zero.mp le]
  rw [draw,dite_eq_left ⟨h,fin⟩, PMF.normalize_apply,mul_left_comm,ENNReal.mul_inv_cancel h fin,mul_one]

private theorem decisive {d q : ℝ≥0∞} (hd : d ≤ 1) (hq : q ≤ 1) :
    (d + q) / 2 ≤ 1 := by
    rw [ENNReal.div_le_iff (by simp) (by simp),one_mul]
    simpa only [one_add_one_eq_two] using add_le_add hd hq

/-- Sampling needs no oracle for d. Sum over n inconclusive draws,
then a decisive outcome o. This gives exactly the normalized law. -/
theorem first (p : PMF (Option X)) {d : ℝ≥0∞} (hd : d ≤ 1) (pos : d ≠ 0) (o : Option X) :
    draw p d o = ∑' n : Nat, (1 - (d + mass p Set.univ) / 2) ^ n * (weight p d o / 2) := by
  have h := decisive hd (show mass p Set.univ ≤ 1 from toOuterMeasure_le_one _ _)
  have nz : (d + mass p Set.univ) / 2 ≠ 0 := by simp [div_eq_mul_inv,pos]
  rw [ENNReal.tsum_mul_right,ENNReal.tsum_geometric,ENNReal.sub_sub_cancel ENNReal.one_ne_top h,
    ← scale p hd o,div_eq_mul_inv _ 2,div_eq_mul_inv _ 2, mul_right_comm _ (draw p d o)]
  rw [← mul_assoc, ← div_eq_mul_inv, ENNReal.inv_mul_cancel nz (ne_top_of_le_ne_top ENNReal.one_ne_top h),one_mul]

theorem step (p : PMF (Option X)) {d : ℝ≥0∞} (hd : d ≤ 1) (x : X) (k : Nat) (E : Set X) :
    (d + mass p Set.univ) * (retry (draw p d) x (k+1)).toOuterMeasure E =
      d * (retry (draw p d) x k).toOuterMeasure E + mass p E := by
  classical
  let Q := retry (draw p d) x k
  rw [retry, PMF.toOuterMeasure_bind_apply, ← ENNReal.tsum_mul_left]
  have split : ∀ o, (d + mass p Set.univ) * (draw p d o *
      (Option.elim o Q PMF.pure).toOuterMeasure E) =
      (if o = none then d * Q.toOuterMeasure E else 0) + (some '' E).indicator p o := by
    intro o
    rw [← mul_assoc, scale p hd]
    cases o with
    | none => simp [weight,Set.indicator]
    | some a => by_cases h : a ∈ E <;>
        simp [weight,Set.indicator,PMF.toOuterMeasure_pure_apply,h]
  refine (tsum_congr split).trans ?_
  rw [ENNReal.tsum_add,tsum_ite_eq,mass,PMF.toOuterMeasure_apply p]

/-- In a fair draw the chance of a decisive outcome is (d + q)/2.
The tail sum counts the expected number of draws. Weighting by the
probability of selecting this stopping length cancels its rarity. -/
theorem weighted_wait {d q : ℝ≥0∞} (hd : d ≤ 1) (hq : q ≤ 1) :
    d * (∑' n : Nat, (1 - (d + q) / 2) ^ n) ≤ 2 := by
  have h := decisive hd hq
  rw [ENNReal.tsum_geometric, ENNReal.sub_sub_cancel ENNReal.one_ne_top h]
  by_cases z : d = 0
  · simp [z]
  have nz : (d + q) / 2 ≠ 0 := by simp [div_eq_mul_inv,z]
  have fin := ne_top_of_le_ne_top ENNReal.one_ne_top h
  calc
    _ ≤ (d + q) * ((d + q) / 2)⁻¹ := mul_le_mul_left le_self_add _
    _ = 2 := by
      have eq : d + q = 2 * ((d + q) / 2) := by
        rw [mul_comm,ENNReal.div_mul_cancel (by simp) (by simp)]
      conv => lhs; lhs; rw [eq]
      rw [mul_assoc,ENNReal.mul_inv_cancel nz fin,mul_one]

/-- Each retry halves the residual error. The discrepancy in the
successful event and the deficit in total success are paid only once. -/
theorem upper (p : PMF (Option X)) {d a ε δ : ℝ≥0∞} (hd : d ≤ 1)
    (x : X) (E : Set X) (event : mass p E ≤ a + ε)
    (hit : d ≤ mass p Set.univ + δ) (k : Nat) :
    d * (retry (draw p d) x k).toOuterMeasure E ≤
      d * (2⁻¹ : ℝ≥0∞) ^ k + (a + ε + δ) := by
  induction k with
  | zero =>
    rw [pow_zero,mul_one]
    exact le_trans (mul_le_of_le_one_right' (toOuterMeasure_le_one _ _)) le_self_add
  | succ k ih =>
    let r := (retry (draw p d) x (k+1)).toOuterMeasure E
    have hr : r ≤ 1 := toOuterMeasure_le_one _ _
    have half : d * (2⁻¹ : ℝ≥0∞) ^ (k+1) + d * (2⁻¹ : ℝ≥0∞) ^ (k+1) =
        d * (2⁻¹ : ℝ≥0∞) ^ k := by
      rw [← mul_add,pow_succ,← mul_add,ENNReal.inv_two_add_inv_two,mul_one]
    apply (ENNReal.mul_le_mul_iff_right (by simp : (2 : ℝ≥0∞) ≠ 0) (by simp)).mp
    rw [two_mul,two_mul,add_add_add_comm,half]
    calc
      d * r + d * r ≤ d * r + (mass p Set.univ + δ) * r :=
        add_le_add le_rfl (mul_le_mul_left hit r)
      _ = (d + mass p Set.univ) * r + δ * r := by rw [add_mul,add_mul,add_assoc]
      _ ≤ _ := by
        unfold r
        rw [step p hd]
        have bound := add_le_add (add_le_add ih event) (mul_le_mul_right hr δ)
        rw [mul_one,add_assoc _ (a + ε) δ,add_assoc _ (a + ε + δ)] at bound
        exact bound

private theorem complement (P : PMF X) (E : Set X) :
    P.toOuterMeasure E + P.toOuterMeasure Eᶜ = 1 := by
  classical
  rw [PMF.toOuterMeasure_apply,PMF.toOuterMeasure_apply,← ENNReal.tsum_add,← P.tsum_coe]
  apply tsum_congr
  intro x
  by_cases h : x ∈ E <;> simp [h]

omit [Nonempty I] [DecidableEq I] in
private theorem charge_sum {Ω : Type} (P : PMF Ω) (tag : Ω → I) (f : I → ℝ≥0∞) :
    ∑' r, P r * (f (tag r) / P.toOuterMeasure {s | tag s = tag r}) ≤ ∑ i, f i := by
  classical
  let g := fun i => f i / P.toOuterMeasure {s | tag s = i}
  have eq : ∑' r, P r * g (tag r) = ∑ i, (P.map tag) i * g i := by
    simp only [PMF.map_apply,← ENNReal.tsum_mul_right,← tsum_fintype (L := SummationFilter.unconditional I)]
    rw [ENNReal.tsum_comm]
    apply tsum_congr
    intro r
    rw [tsum_eq_single (tag r) (fun i h => by simp [h])]
    simp
  refine eq.le.trans (Finset.sum_le_sum fun i _ => ?_)
  rw [← PMF.toOuterMeasure_apply_singleton,PMF.toOuterMeasure_map_apply]
  change P.toOuterMeasure {s | tag s = i} * (f i / P.toOuterMeasure {s | tag s = i}) ≤ f i
  rw [mul_comm]
  rw [div_eq_mul_inv,mul_assoc]
  exact mul_le_of_le_one_right' (ENNReal.inv_mul_le_one _)

omit [Nonempty I] [DecidableEq I] in
/-- Expected number of raw draws for k decisive rounds, counting
even rounds after an early success. The initial sample is separate. -/
theorem expected_draws {Ω : Type} (P : PMF Ω) (tag : Ω → I)
    (trial : Ω → PMF (Option X)) (k : Nat) :
    let d := fun r => P.toOuterMeasure {s | tag s = tag r}
    (∑' r, P r * (k * (∑' n : Nat, (1 - (d r + mass (trial r) Set.univ) / 2)^n))) ≤
      k * (Fintype.card I * (2 : ℝ≥0∞)) := by
  intro d
  have cost := charge_sum P tag (fun _ => 2)
  rw [Finset.sum_const,Finset.card_univ,nsmul_eq_mul] at cost
  simp_rw [mul_left_comm (P _) (k : ℝ≥0∞)]
  rw [ENNReal.tsum_mul_left]
  apply mul_le_mul_right
  refine le_trans (ENNReal.tsum_le_tsum fun r => mul_le_mul_right ?_ (P r)) cost
  have hd : d r ≤ 1 := toOuterMeasure_le_one _ _
  have hq : mass (trial r) Set.univ ≤ 1 := toOuterMeasure_le_one _ _
  rw [ENNReal.le_div_iff_mul_le (.inr (by simp : (2 : ℝ≥0∞) ≠ 0))
    (.inr (by simp : (2 : ℝ≥0∞) ≠ ⊤)),mul_comm]
  exact weighted_wait hd hq

omit [Nonempty I] [DecidableEq I] in
/-- Average over a sampled class (for example, the number of delivered
challenges). Classes below τ cost at most τ each. For the rest, charge
disagreements between independent runs to the joint event divided by τ. -/
theorem aggregate {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (tag realTag : Ω → I) (live : Ω → X) (run : Ω → PMF X)
    (bad : Set (Ω × Ω)) {τ tail err : ℝ≥0∞} (pos : τ ≠ 0) (fin : τ ≠ ⊤)
    (localBound : ∀ r E,
      (PMF.uniformOfFintype Ω).toOuterMeasure {s | tag s = tag r} *
        (run r).toOuterMeasure E ≤
      (PMF.uniformOfFintype Ω).toOuterMeasure {s | tag s = tag r} * tail +
        ((PMF.uniformOfFintype Ω).toOuterMeasure {s | realTag s = tag r ∧ live s ∈ E} + err +
          (PMF.uniformOfFintype Ω).toOuterMeasure {s | (r,s) ∈ bad})) :
    StatClose (tail + Fintype.card I * (err + τ) +
      (PMF.uniformOfFintype (Ω × Ω)).toOuterMeasure bad / τ)
      ((PMF.uniformOfFintype Ω).map live) ((PMF.uniformOfFintype Ω).bind run) := by
  classical
  let P := PMF.uniformOfFintype Ω
  let d := fun i => P.toOuterMeasure {s | tag s = i}
  let risk := fun r => P.toOuterMeasure {s | (r,s) ∈ bad}
  have upperBound (E : Set X) :
      (P.bind run).toOuterMeasure E ≤ (P.map live).toOuterMeasure E +
        (tail + Fintype.card I * (err + τ) +
          (PMF.uniformOfFintype (Ω × Ω)).toOuterMeasure bad / τ) := by
    let a := fun i => P.toOuterMeasure {s | realTag s = i ∧ live s ∈ E}
    let charge := fun i => a i + (err + τ)
    have finite (i : I) : d i ≠ ⊤ :=
      ne_top_of_le_ne_top ENNReal.one_ne_top (toOuterMeasure_le_one _ _)
    have point (r : Ω) :
        (run r).toOuterMeasure E ≤ tail + charge (tag r) / d (tag r) + risk r / τ := by
      by_cases small : d (tag r) ≤ τ
      · have h : d (tag r) ≤ charge (tag r) := small.trans (le_add_self.trans le_add_self)
        have nz : d (tag r) ≠ 0 := by
          apply ne_of_gt
          have sub : {r} ⊆ {s | tag s = tag r} := Set.singleton_subset_iff.mpr rfl
          have le : P.toOuterMeasure {r} ≤ d (tag r) := MeasureTheory.OuterMeasure.mono _ sub
          rw [PMF.toOuterMeasure_apply_singleton] at le
          exact lt_of_lt_of_le (by simp [P, PMF.uniformOfFintype_apply]) le
        have one : 1 ≤ charge (tag r) / d (tag r) := by
          rw [ENNReal.le_div_iff_mul_le (.inl nz) (.inl (finite _)),one_mul]
          exact h
        exact (toOuterMeasure_le_one _ _).trans (one.trans (le_add_self.trans le_self_add))
      · have le := le_of_not_ge small
        have nz := ne_of_gt (lt_of_lt_of_le (pos_iff_ne_zero.mpr pos) le)
        apply (ENNReal.mul_le_mul_iff_right nz (finite _)).mp
        rw [mul_add,mul_add,mul_comm _ (charge _ / _),ENNReal.div_mul_cancel nz (finite _),add_assoc]
        refine (localBound r E).trans (add_le_add le_rfl (add_le_add ?_ ?_))
        · exact add_le_add le_rfl le_self_add
        · exact (le_of_eq (ENNReal.div_mul_cancel pos fin).symm).trans
            (by rw [mul_comm]; exact mul_le_mul_left le _)
    have total : ∑ i, a i = (P.map live).toOuterMeasure E := by
      rw [PMF.toOuterMeasure_map_apply,PMF.toOuterMeasure_apply,← tsum_fintype (L := SummationFilter.unconditional I)]
      simp only [a,PMF.toOuterMeasure_apply]
      rw [ENNReal.tsum_comm]
      apply tsum_congr
      intro r
      rw [tsum_eq_single (realTag r) (fun i h => by simp [Ne.symm h])]
      by_cases h : live r ∈ E <;> simp [h]
    have cost := charge_sum P tag charge
    simp only [charge,Finset.sum_add_distrib,total,Finset.sum_const,Finset.card_univ,
      nsmul_eq_mul] at cost
    have loss : ∑' r, P r * (risk r / τ) =
        (PMF.uniformOfFintype (Ω × Ω)).toOuterMeasure bad / τ := by
      rw [uniform_prod,PMF.toOuterMeasure_bind_apply]
      simp only [div_eq_mul_inv,← mul_assoc,ENNReal.tsum_mul_right,
        PMF.toOuterMeasure_map_apply]
      rfl
    rw [PMF.toOuterMeasure_bind_apply]
    refine (ENNReal.tsum_le_tsum fun r => mul_le_mul_right (point r) (P r)).trans ?_
    simp only [mul_add,ENNReal.tsum_add,ENNReal.tsum_mul_right,P.tsum_coe,one_mul,loss]
    rw [← add_assoc _ _ (_ / τ),add_left_comm _ tail]
    exact add_le_add (add_le_add le_rfl cost) le_rfl
  intro E
  refine ⟨?_,upperBound E⟩
  apply (ENNReal.add_le_add_iff_left (ne_top_of_le_ne_top ENNReal.one_ne_top
    (toOuterMeasure_le_one (P.map live) Eᶜ))).mp
  rw [add_comm _ ((P.map live).toOuterMeasure E),complement,← complement (P.bind run) E,
    add_comm _ ((P.bind run).toOuterMeasure E + _),add_right_comm,add_assoc]
  exact add_le_add le_rfl (upperBound Eᶜ)

end Race
end Verity
