module

public import Proofs.Core.Game.Retry

/-! A finite implementation of the stopping-length race.
Only sampling and equality of tags are needed. The class probabilities
appear in the proof, never as inputs to the sampler. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
open scoped ENNReal
variable {X Ω I : Type}

/-- Even with early stopping, the law is the same as drawing a fixed
batch of k independent samples and selecting the first success. -/
theorem retry_samples (p : PMF (Option X)) (x : X) (k : Nat) :
    retry p x k = ((List.replicate k p).mapM id).map fun ys =>
      (ys.findSome? id).getD x := by
  induction k with
  | zero =>
    rw [retry,List.replicate_zero,List.mapM_nil]
    exact (PMF.pure_map (fun ys : List (Option X) => (ys.findSome? id).getD x) []).symm
  | succ k ih =>
    rw [retry, List.replicate_succ, List.mapM_cons]
    let draws := (List.replicate k p).mapM id
    change _ = (p.bind fun y => draws.bind fun ys => PMF.pure (y :: ys)).map _
    rw [PMF.map_bind]
    apply congrArg (PMF.bind p)
    funext y
    rw [PMF.map_bind]
    simp only [PMF.pure_map,List.findSome?_cons,id_eq]
    cases y with
    | some z => exact (PMF.bind_const draws (PMF.pure z)).symm
    | none => exact ih

namespace Race
variable [DecidableEq I]

/-- One fair choice. The outer option distinguishes inconclusive draws.
A matching reference sample consumes a retry. A trial success returns a value. -/
noncomputable def attempt (P : PMF Ω) (tag : Ω → I) (i : I) (p : PMF (Option X)) :=
  (PMF.uniformOfFintype Bool).bind fun b =>
    if b then p.map (Option.map some)
    else P.map fun s => if tag s = i then some none else none

private theorem hit (P : PMF Ω) (tag : Ω → I) (i : I) (p : PMF (Option X)) (o : Option X) :
    attempt P tag i p (some o) = weight p (P.toOuterMeasure {s | tag s = i}) o / 2 := by
  classical
  simp only [attempt,PMF.bind_apply,tsum_bool,PMF.uniformOfFintype_apply,Fintype.card_bool,
    Nat.cast_ofNat,Bool.false_eq_true,ite_false,ite_true,PMF.map_apply]
  cases o with
  | none =>
    have g (x : Option X) : some (none : Option X) ≠ Option.map some x := by cases x <;> simp
    simp [g,weight,PMF.toOuterMeasure_apply,Set.indicator,div_eq_mul_inv,mul_comm]
    congr 1
    apply tsum_congr
    intro s
    by_cases h : tag s = i <;> simp [h]
  | some x =>
    have f (s : Ω) : some (some x) ≠ (if tag s = i then some none else none) := by split <;> simp
    have g (y : Option X) : some (some x) = Option.map some y ↔ y = some x := by
      cases y <;> simp [eq_comm]
    simp [f,g,weight,div_eq_mul_inv,mul_comm]

private theorem none_add (p : PMF (Option X)) : p none + mass p Set.univ = 1 := by
  classical
  have h : ∀ o, (if o = none then p none else 0) + (some '' Set.univ).indicator p o = p o := by
    intro o
    cases o <;> simp [Set.indicator]
  have eq := tsum_congr (L := SummationFilter.unconditional _) h
  rw [ENNReal.tsum_add,tsum_ite_eq,p.tsum_coe] at eq
  rwa [mass,PMF.toOuterMeasure_apply]

private theorem miss (P : PMF Ω) (tag : Ω → I) (i : I) (p : PMF (Option X)) :
    attempt P tag i p none = 1 - (P.toOuterMeasure {s | tag s = i} + mass p Set.univ) / 2 := by
  classical
  let d := P.toOuterMeasure {s | tag s = i}
  let a := attempt P tag i p
  have h' : mass a Set.univ = (d + mass p Set.univ) / 2 := by
    have hr : (fun s => if tag s = i then some (none : Option X) else none) ⁻¹'
        (some '' Set.univ) = {s | tag s = i} := by
      ext s
      by_cases h : tag s = i <;> simp [h]
    have hp : (Option.map (@some X)) ⁻¹' (some '' Set.univ) = some '' Set.univ := by
      ext o
      cases o <;> simp
    simp only [mass,a,attempt,PMF.toOuterMeasure_bind_apply,tsum_bool,PMF.uniformOfFintype_apply,
      Fintype.card_bool,Nat.cast_ofNat,Bool.false_eq_true,ite_false,ite_true,
      PMF.toOuterMeasure_map_apply,hr,hp,d,div_eq_mul_inv,mul_comm (2 : ℝ≥0∞)⁻¹,add_mul]
  change a none = 1 - (d + mass p Set.univ) / 2
  rw [← h']
  exact (ENNReal.sub_eq_of_eq_add
    (ne_top_of_le_ne_top ENNReal.one_ne_top (toOuterMeasure_le_one _ _)) (none_add a).symm).symm

private theorem next_apply (a : PMF (Option X)) (q : PMF X) (o : X) :
    a.bind (Option.elim · q PMF.pure) o = a (some o) + a none * q o := by
  classical
  have split : ∀ y, a y * (Option.elim y q PMF.pure) o =
      (if y = some o then a (some o) else 0) + (if y = none then a none * q o else 0) := by
    intro y
    cases y with
    | none => simp
    | some x => by_cases e : x = o <;> simp [PMF.pure_apply,e,Ne.symm]
  rw [PMF.bind_apply,tsum_congr split,ENNReal.tsum_add,tsum_ite_eq,tsum_ite_eq]

private theorem fixed (P : PMF Ω) (tag : Ω → I) (i : I) (p : PMF (Option X))
    (pos : P.toOuterMeasure {s | tag s = i} ≠ 0) :
    let a := attempt P tag i p
    let q := draw p (P.toOuterMeasure {s | tag s = i})
    a.bind (Option.elim · q PMF.pure) = q := by
  intro a q
  ext o
  rw [next_apply]
  simp only [a,q,hit,miss,first p (toOuterMeasure_le_one _ _) pos]
  symm
  conv_lhs => rw [tsum_eq_zero_add' ENNReal.summable]
  simp only [pow_zero,one_mul,pow_succ',mul_assoc,ENNReal.tsum_mul_left]

/-- A cap of n independent draws adds only the probability that all were inconclusive. -/
private theorem truncate (a : PMF (Option X)) (q : PMF X) (fallback : X)
    (h : a.bind (Option.elim · q PMF.pure) = q) (n : Nat) :
    StatClose (a none ^ n) q (retry a fallback n) := by
  induction n with
  | zero =>
    intro E
    rw [pow_zero]
    exact ⟨(toOuterMeasure_le_one _ _).trans le_add_self,(toOuterMeasure_le_one _ _).trans le_add_self⟩
  | succ n ih =>
    classical
    have next := StatClose.bind_mean a
      (f := (Option.elim · q PMF.pure)) (g := (Option.elim · (retry a fallback n) PMF.pure))
      (fun o => if o = none then a none ^ n else 0)
      (by rintro (_|x); exact ih; exact StatClose.refl _)
    simp only [h,mul_ite,mul_zero,tsum_ite_eq] at next
    rw [retry,pow_succ']
    exact next

end Race

/-- Replacing a trial by one within ε costs at most ε per retry. -/
theorem StatClose.retries {p q : PMF (Option X)} {ε : ℝ≥0∞}
    (h : StatClose ε p q) (x : X) (k : Nat) :
    StatClose (k * ε) (Verity.retry p x k) (Verity.retry q x k) := by
  induction k with
  | zero => simpa only [Nat.cast_zero,zero_mul,Verity.retry] using StatClose.refl (PMF.pure x)
  | succ k ih =>
    rw [Verity.retry,Verity.retry,Nat.cast_succ,add_mul,one_mul,add_comm]
    refine (h.bind (Option.elim · (Verity.retry p x k) PMF.pure)).trans (StatClose.bind_right q ?_)
    rintro (_|y)
    · exact ih
    · exact (StatClose.refl _).mono bot_le

namespace Race
variable [DecidableEq I] [Fintype I]

/-- Sample one reference, then make at most k rounds of at most n calls each.
Every call uses a fresh trial or a fresh reference, at the same initial state. -/
noncomputable def capped (P : PMF Ω) (tag : Ω → I) (trial : Ω → PMF (Option X))
    (fallback : X) (k n : Nat) :=
  P.bind fun r => retry (retry (attempt P tag (tag r) (trial r)) none n) fallback k

omit [Fintype I] in
/-- An exact fixed budget for the same output law. Each of the k rows
uses n independent fair choices, including rows after an early success. -/
theorem capped_samples (P : PMF Ω) (tag : Ω → I) (trial : Ω → PMF (Option X))
    (fallback : X) (k n : Nat) :
    capped P tag trial fallback k n = P.bind fun r =>
      let one := attempt P tag (tag r) (trial r)
      let row := ((List.replicate n one).mapM id).map fun ys => (ys.findSome? id).getD none
      ((List.replicate k row).mapM id).map fun ys => (ys.findSome? id).getD fallback := by
  simp only [capped,retry_samples]

/-- The loss depends on the number of stopping lengths, independent of the
number of challenge transcripts. The sampler never computes their probabilities. -/
theorem capped_close (P : PMF Ω) (full : ∀ r, P r ≠ 0)
    (tag : Ω → I) (trial : Ω → PMF (Option X)) (fallback : X) (k n : Nat) :
    StatClose (k * (Fintype.card I * (2 : ℝ≥0∞)) / (n + 1))
      (P.bind fun r => retry (draw (trial r) (P.toOuterMeasure {s | tag s = tag r})) fallback k)
      (capped P tag trial fallback k n) := by
  let a := fun r => attempt P tag (tag r) (trial r)
  refine (StatClose.bind_mean P (fun r => k * ((a r none) ^ n)) ?_).mono ?_
  · intro r
    have pos : P.toOuterMeasure {s | tag s = tag r} ≠ 0 := by
      have e : P.toOuterMeasure {r} ≤ P.toOuterMeasure {s | tag s = tag r} :=
        MeasureTheory.OuterMeasure.mono P.toOuterMeasure
          (show {r} ⊆ {s | tag s = tag r} from Set.singleton_subset_iff.mpr rfl)
      rw [PMF.toOuterMeasure_apply_singleton] at e
      exact ne_of_gt (lt_of_lt_of_le (pos_iff_ne_zero.mpr (full r)) e)
    exact (truncate _ _ none (fixed P tag (tag r) (trial r) pos) n).retries fallback k
  rw [ENNReal.le_div_iff_mul_le (by left; simp) (by left; simp),← ENNReal.tsum_mul_right]
  refine le_trans (ENNReal.tsum_le_tsum fun r => ?_) (expected_draws P tag trial k)
  rw [mul_assoc,mul_assoc]
  apply mul_le_mul_right
  apply mul_le_mul_right
  simp only [a,miss]
  refine le_trans ?_ (ENNReal.sum_le_tsum (Finset.range (n+1)))
  refine le_trans ?_ (Finset.sum_le_sum (fun j hj =>
    pow_le_pow_of_le_one bot_le (tsub_le_self : 1 - _ ≤ (1:ℝ≥0∞))
      (Nat.le_of_lt_succ (Finset.mem_range.mp hj))))
  simp [nsmul_eq_mul,mul_comm]

end Race

namespace Race
variable {Y : Type}

/-- Mean number of primitive calls. The count is private to the sampler.
It may be correlated with its output. -/
noncomputable def calls (p : PMF (X × Nat)) : ℝ≥0∞ :=
  ∑' z, p z * z.2

theorem calls_bind (p : PMF X) (f : X → PMF (Y × Nat)) :
    calls (p.bind f) = ∑' x, p x * calls (f x) := by
  simp only [calls,PMF.bind_apply,← ENNReal.tsum_mul_right,← ENNReal.tsum_mul_left,mul_assoc]
  rw [ENNReal.tsum_comm]

private theorem calls_pure (x : X × Nat) : calls (PMF.pure x) = x.2 := by
  classical
  simp [calls,PMF.pure_apply,ite_mul]

theorem calls_map (p : PMF X) (f : X → Y × Nat) :
    calls (p.map f) = ∑' x, p x * (f x).2 := by
  rw [← PMF.bind_pure_comp,calls_bind]
  simp only [Function.comp_def,calls_pure]

private theorem calls_add (p : PMF (X × Nat)) (c : Nat) :
    calls (p.map (fun z => (z.1,c + z.2))) = c + calls p := by
  rw [calls_map]
  simp only [Nat.cast_add,mul_add,ENNReal.tsum_add,ENNReal.tsum_mul_right,
    p.tsum_coe,one_mul,calls]

/-- Instrument the same early return as `retry`, charging the actual
cost of each attempted sample, including the last one. -/
noncomputable def countedRetry (p : PMF (Option X × Nat)) (x : X) : Nat → PMF (X × Nat)
  | 0 => PMF.pure (x,0)
  | k+1 => p.bind fun z =>
    match z.1 with
    | some y => PMF.pure (y,z.2)
    | none => (countedRetry p x k).map fun t => (t.1,z.2 + t.2)

theorem countedRetry_result (p : PMF (Option X × Nat)) (x : X) (k : Nat) :
    (countedRetry p x k).map Prod.fst = retry (p.map Prod.fst) x k := by
  induction k with
  | zero => rw [countedRetry,PMF.pure_map,retry]
  | succ k ih =>
    rw [countedRetry,PMF.map_bind,retry,PMF.bind_map]
    apply congrArg (PMF.bind p)
    funext z
    rcases z with ⟨_|y,c⟩
    · exact (PMF.map_comp _ _ _).trans ih
    · exact PMF.pure_map _ _

theorem countedRetry_calls (p : PMF (Option X × Nat)) (x : X) (k : Nat) :
    calls (countedRetry p x k) =
      (∑ j ∈ Finset.range k, (p.map Prod.fst none)^j) * calls p := by
  classical
  induction k with
  | zero => simp [countedRetry,calls_pure]
  | succ k ih =>
    let q := countedRetry p x k
    have step (z : Option X × Nat) :
        calls (match z.1 with
          | some y => PMF.pure (y,z.2)
          | none => q.map fun t => (t.1,z.2 + t.2)) =
        z.2 + if none = z.1 then calls q else 0 := by
      rcases z with ⟨_|y,c⟩ <;> simp [calls_add,calls_pure]
    rw [countedRetry,calls_bind]
    change (∑' z, p z * calls (match z.1 with
        | some y => PMF.pure (y,z.2)
        | none => q.map fun t => (t.1,z.2 + t.2))) = _
    simp only [step,mul_add,ENNReal.tsum_add]
    have eq : (∑' z, p z * (if none = z.1 then calls q else 0)) =
        (p.map Prod.fst none) * calls q := by
      rw [PMF.map_apply,← ENNReal.tsum_mul_right]
      simp only [mul_ite,ite_mul,mul_zero,zero_mul]
    rw [eq,Finset.sum_range_succ',pow_zero,add_mul,one_mul,add_comm _ (calls p)]
    simp only [pow_succ',← Finset.mul_sum,mul_assoc]
    rw [← ih]
    rfl

variable [DecidableEq I]

/-- The finite sampler, with one call for the initial reference and
one per fresh attempt. Both loops stop as soon as they have a result. -/
noncomputable def counted (P : PMF Ω) (tag : Ω → I) (trial : Ω → PMF (Option X))
    (fallback : X) (k n : Nat) :=
  P.bind fun r =>
    let a := attempt P tag (tag r) (trial r)
    let row := countedRetry (a.map fun y => (y,1)) none n
    (countedRetry row fallback k).map fun z => (z.1,1 + z.2)

private theorem unit_result (p : PMF X) :
    ((p.map fun y => (y,(1 : Nat))).map Prod.fst) = p := by
  rw [PMF.map_comp]
  exact PMF.map_id _

theorem counted_result (P : PMF Ω) (tag : Ω → I) (trial : Ω → PMF (Option X))
    (fallback : X) (k n : Nat) :
    (counted P tag trial fallback k n).map Prod.fst = capped P tag trial fallback k n := by
  rw [counted,PMF.map_bind,capped]
  apply congrArg (PMF.bind P)
  funext r
  let a := attempt P tag (tag r) (trial r)
  let row := countedRetry (a.map fun y => (y,1)) none n
  rw [PMF.map_comp]
  change (countedRetry row fallback k).map Prod.fst = _
  rw [countedRetry_result]
  unfold row
  rw [countedRetry_result,unit_result]

/-- The mean call bound holds for every finite cap n, even if that cap
is exponential. It includes the initial sample and is averaged over it. -/
theorem counted_calls [Fintype I] (P : PMF Ω) (tag : Ω → I) (trial : Ω → PMF (Option X))
    (fallback : X) (k n : Nat) :
    calls (counted P tag trial fallback k n) ≤ 1 + k * (Fintype.card I * (2 : ℝ≥0∞)) := by
  rw [counted,calls_bind]
  simp only [calls_add,Nat.cast_one,mul_add,mul_one,ENNReal.tsum_add,P.tsum_coe]
  apply add_le_add le_rfl
  refine le_trans (ENNReal.tsum_le_tsum fun r => ?_) (expected_draws P tag trial k)
  apply mul_le_mul_right
  let a := attempt P tag (tag r) (trial r)
  let row := countedRetry (a.map fun y => (y,1)) none n
  have bound : (∑ j ∈ Finset.range k, (row.map Prod.fst none)^j) ≤ (k : ℝ≥0∞) := by
    refine le_trans (Finset.sum_le_sum fun j _ => pow_le_one₀ bot_le ((row.map Prod.fst).coe_le_one none)) ?_
    simp
  rw [countedRetry_calls]
  apply mul_le_mul' bound
  rw [countedRetry_calls,unit_result,calls_map]
  simp only [Nat.cast_one,mul_one,PMF.tsum_coe,miss]
  exact ENNReal.sum_le_tsum _

/-- A finite cutoff with at most another 2⁻ᵏ of error. Its binary
length grows linearly in k and logarithmically in the tag count. -/
def cutoff (L k : Nat) := k * (L * 2) * 2^k

theorem cutoff_error (L k : Nat) :
    k * (L * (2 : ℝ≥0∞)) / (↑(cutoff L k) + 1) ≤ (2⁻¹ : ℝ≥0∞) ^ k := by
  rw [ENNReal.div_le_iff (by simp) (by simp),cutoff]
  simp only [Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat]
  refine le_trans ?_ (mul_le_mul_right (le_self_add : _ ≤ _ + (1 : ℝ≥0∞)) _)
  rw [mul_left_comm ((2⁻¹ : ℝ≥0∞)^k),← mul_pow,ENNReal.inv_mul_cancel (by simp) (by simp),one_pow,mul_one]


private theorem retry_le (p : PMF (Option X)) (x y : X) (ne : y ≠ x) (k : Nat) :
    retry p x k y ≤ k * p (some y) := by
  classical
  induction k with
  | zero => simp [retry,PMF.pure_apply,ne]
  | succ k ih =>
    rw [retry,next_apply,Nat.cast_succ,add_mul,one_mul,add_comm (↑k * p (some y))]
    exact add_le_add le_rfl ((mul_le_of_le_one_left' (p.coe_le_one none)).trans ih)

/-- Two stopping lengths suffice to witness the cost of a hard cap.
Let a reference stop late with probability d. Each fixed-path trial
independently reproduces the exact reference distribution, keeping the
sample only if it stops at the chosen length. Returning the early stop
on exhaustion loses at least d/2 whenever kn·d ≤ 1. This bound concerns this
particular sampler. -/
theorem rare_stop (P : PMF Bool) (k n : Nat) (rare : k * n * P true ≤ 1) {ε : ℝ≥0∞} :
    let trial := fun r => P.map fun b => if b = r then some b else none
    StatClose ε P (capped P id trial false k n) → P true / 2 ≤ ε := by
  intro trial h
  let run := fun r => retry (retry (attempt P id r (trial r)) none n) false k
  have stop (r : Bool) :
      run r true ≤ k * (n * ((if r then P true else 0) / 2)) := by
    refine (retry_le _ false true (by decide) _).trans (mul_le_mul_right ?_ _)
    refine (retry_le _ none (some true) (by simp) _).trans (mul_le_mul_right ?_ _)
    rw [hit]
    cases r <;> simp [weight,trial,PMF.map_apply]
  have prob : capped P id trial false k n true ≤ P true / 2 := by
    change (P.bind run) true ≤ _
    rw [PMF.bind_apply]
    refine le_trans (ENNReal.tsum_le_tsum fun r => mul_le_mul_right (stop r) (P r)) ?_
    simp only [tsum_bool,Bool.false_eq_true,ite_false,ite_true,ENNReal.zero_div,mul_zero,zero_add]
    rw [mul_left_comm (P true),mul_left_comm (P true),
      ← mul_assoc (k : ℝ≥0∞),← mul_assoc (k * n : ℝ≥0∞)]
    exact mul_le_of_le_one_left' rare
  have e := (h {true}).1
  rw [PMF.toOuterMeasure_apply_singleton,PMF.toOuterMeasure_apply_singleton] at e
  have fin : P true ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top (P.coe_le_one _)
  apply ENNReal.le_of_add_le_add_left (ENNReal.div_ne_top fin (by simp : (2 : ℝ≥0∞) ≠ 0))
  rw [ENNReal.add_halves]
  exact e.trans (add_le_add prob le_rfl)

/-- At any finite budget there is a two-length law whose error is
at least 1/(2(kn+1)), even with ideal fixed-path trials. -/
theorem two_lengths (k n : Nat) :
    ∃ P : PMF Bool, ∀ ε, StatClose ε P
        (capped P id (fun r => P.map fun b => if b = r then some b else none) false k n) →
      (k * n + 1 : ℝ≥0∞)⁻¹ / 2 ≤ ε := by
  let d := (k * n + 1 : ℝ≥0∞)⁻¹
  have hd : d ≤ 1 := ENNReal.inv_le_one.mpr le_add_self
  let P := PMF.ofFintype (fun b : Bool => if b then d else 1 - d) (by
    simp [add_tsub_cancel_of_le hd])
  have e : P true = d := by simp [P]
  have rare : (k * n : ℝ≥0∞) * P true ≤ 1 := by
    rw [e]
    exact (mul_le_mul_left (le_self_add : _ ≤ (k * n + 1 : ℝ≥0∞)) d).trans (ENNReal.mul_inv_le_one _)
  refine ⟨P,fun ε h => ?_⟩
  exact (congrArg (· / 2) e.symm).trans_le (rare_stop P k n rare h)

end Race
end Verity
