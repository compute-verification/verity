module

public import security.Proofs.Protocols.Subset

/-! Independent parent draws with replacement. The lists count outcomes.
    Evaluation of the sampler needs only the selected indices. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.SPOT
variable {B : Type}

def draws (ids : List B) : Nat → List (List B)
  | 0 => [[]]
  | k+1 => ids.flatMap fun b => (draws ids k).map (b :: ·)

theorem draws_length (ids : List B) (k : Nat) : (draws ids k).length = ids.length^k := by
  induction k with
  | zero => simp [draws]
  | succ k ih =>
    simp [draws,List.length_flatMap,List.map_const',List.sum_replicate_nat,ih,
      Nat.pow_succ,Nat.mul_comm]

theorem draws_count (ids : List B) (k : Nat) (p : B → Bool) :
    (draws ids k).countP (fun l => l.all p) = (ids.countP p)^k := by
  induction k with
  | zero => simp [draws]
  | succ k ih =>
    let ls := draws ids k
    suffices ∀ as : List B, (as.flatMap fun a => ls.map (a :: ·)).countP (fun l => l.all p) =
        as.countP p * ls.countP (fun l => l.all p) by
      rw [draws,this,show ls = draws ids k from rfl,ih,Nat.pow_succ,Nat.mul_comm]
    intro as
    induction as with
    | nil => simp
    | cons a as prev =>
      rw [List.flatMap_cons,List.countP_append,List.countP_map,prev,List.countP_cons]
      cases h : p a <;> simp [Function.comp_def,h,Nat.add_mul,Nat.add_comm]

/-- Check every child in each selected parent. This also covers checking
    the parent value itself by taking one child per parent. -/
def allChildren (n : B → Nat) : SamplingDesign (List B) Unit n where
  stageOne := id
  stageTwo bs _ := some (pool n bs)
  selected_parent := by
    intro bs _ xs h i hi
    cases h
    obtain ⟨b,hb,m⟩ := List.mem_flatMap.mp hi
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp m
    exact hb

theorem selected_all {n : B → Nat} {P : (b : B) → Fin (n b) → Prop} {l : List B} {r : Unit} :
    Security.Selected (allChildren n) (l,r) P ↔ ∀ b ∈ l, ∀ i, P b i := by
  constructor
  · intro h b hb i
    exact h ⟨b,i⟩ (List.mem_flatMap.mpr ⟨b,hb,List.mem_map_of_mem (List.mem_finRange i)⟩)
  · intro h i hi
    obtain ⟨b,hb,m⟩ := List.mem_flatMap.mp hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp m
    exact h b hb j

/-- If at least one position in r is incorrect, r independent checks
    halve the probability of accepting. Repeat this b times. -/
theorem repeated_bound {N a r : Nat} (pos : 0 < r) (hit : N ≤ r * (N-a))
    (le : a ≤ N) (b : Nat) : a^(r*b) * 2^b ≤ N^(r*b) := by
  have grow (i : Nat) : a^(i+1) + (i+1)*(N-a)*a^i ≤ N^(i+1) := by
    induction i with
    | zero => simp; omega
    | succ i ih =>
      have h := Nat.mul_le_mul_right a ih
      rw [Nat.add_mul, Nat.mul_assoc _ (a^i),← Nat.pow_succ,← Nat.pow_succ] at h
      rw [Nat.succ_mul (i+1),Nat.add_mul,Nat.add_assoc,← Nat.add_assoc]
      apply Nat.le_trans (Nat.add_le_add h (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left le _)))
      rw [Nat.pow_succ N (i+1),Nat.mul_comm (N-a),← Nat.mul_add,Nat.add_sub_of_le le]
      exact Nat.le_refl _
  have half : a^r*2 ≤ N^r := by
    cases r with
    | zero => contradiction
    | succ i =>
      rw [Nat.mul_two]
      refine Nat.le_trans (Nat.add_le_add (Nat.le_refl _) ?_) (grow i)
      rw [Nat.pow_succ,Nat.mul_comm]
      exact Nat.mul_le_mul_right _ (Nat.le_trans le hit)
  rw [Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
  exact Nat.pow_le_pow_left half b


open Security

/-- Exact coverage cost. Repeated indices keep their multiplicities. -/
theorem replacement (n : B → Nat) (ids : List B) (positive : 0 < ids.length)
    (k : Nat) (condition : (B → Bool) → Prop) {ε : ErrorRate}
    (valid : ε.valid = true)
    (risk : ∀ M, condition M →
      (ids.length-ids.countP M)^k * ε.denominator ≤ ids.length^k * ε.numerator) :
    Coverage (allChildren n) (draws ids k) [()] condition ε := by
  classical
  have len : ((draws ids k).flatMap fun a => [()].map (Prod.mk a)).length = ids.length^k := by
    simp [List.length_flatMap,List.map_const',List.sum_replicate_nat,draws_length]
  refine ⟨valid,by rw [len]; exact Nat.pow_pos positive,?_⟩
  intro M meets bad forced
  have pos := Nat.lt_of_le_of_lt (Nat.zero_le _) (show ε.numerator < ε.denominator from
    of_decide_eq_true valid)
  rw [len,ErrorRate.allowance,Nat.le_div_iff_mul_le pos]
  refine Nat.le_trans (Nat.mul_le_mul_right _ ?_) (risk M meets)
  let p (b : B) := !(M b)
  have c : ids.length - ids.countP M = ids.countP p := by
    have h := List.length_eq_countP_add_countP M (l := ids)
    have e : (fun b => decide (¬M b = true)) = p := by funext b; simp [p]
    rw [e] at h
    omega
  rw [c,← draws_count]
  unfold hits
  rw [List.countP_flatMap]
  generalize h : draws ids k = ls
  rw [h] at forced
  clear h
  induction ls with
  | nil => simp
  | cons l ls ih =>
    have tail := ih (fun a ha => forced a (List.mem_cons_of_mem _ ha))
    rw [List.map_cons,List.sum_cons,List.countP_cons,Nat.add_comm (ls.countP _)]
    apply Nat.add_le_add _ tail
    simp only [Function.comp_apply,List.map_cons,List.map_nil,List.countP_cons,List.countP_nil,decide_eq_true_eq,Nat.zero_add]
    split
    · rename_i selected
      have yes : l.all p = true := by
        apply List.all_eq_true.mpr
        intro b hb
        have h : M b ≠ true := by
          intro no
          obtain ⟨i,hi⟩ := forced l (by simp) b hb no
          exact (selected_all.mp selected) b hb i hi
        simp [p,h]
      simp [yes]
    · exact Nat.zero_le _

theorem coverage_repeated (n : B → Nat) (ids : List B) (positive : 0 < ids.length)
    (e r b : Nat) (enough : ids.length ≤ r * (e+1)) (security : 0 < b) :
    Coverage (allChildren n) (draws ids (r*b)) [()] (fun M => e < ids.countP M) ⟨1,2^b⟩ := by
  apply replacement n ids positive (r*b) _
  · change decide (1 < 2^b) = true
    exact decide_eq_true (Nat.one_lt_two_pow (Nat.ne_of_gt security))
  intro M many
  have pos : 0 < r := Nat.pos_of_ne_zero (fun h => by rw [h,Nat.zero_mul] at enough; omega)
  have size : ids.countP M ≤ ids.length := List.countP_le_length
  rw [Nat.mul_one]
  apply repeated_bound pos _ (Nat.sub_le _ _)
  exact Nat.le_trans enough (Nat.mul_le_mul_left _ (by omega))

end Verity.SPOT
