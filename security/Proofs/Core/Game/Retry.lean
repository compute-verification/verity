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

end Verity
