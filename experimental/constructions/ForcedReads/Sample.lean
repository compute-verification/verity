import constructions.ForcedReads.Sound
import constructions.Common.Count

/-! The sample: a COUNT over the sample coin alone, no assumption. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution Verity.Security

variable {I : Inputs}

/-! The sample. -/

/-- Common's `hits_compl`, of a Bool test. -/
theorem count_not {A : Type} (p : A → Bool) (l : List A) : l.countP (fun x => !p x) + l.countP p = l.length := by
  simpa [hits,Nat.add_comm] using hits_compl l (p · = true)

/-- **A sample misses e + 1 failing reads on few coins.** If more than e of n reads fail, the coins
    whose t sampled reads all pass number at most (n − (e+1))^t of the n^t: a share at most
    (1 − (e+1)/n)^t. A COUNT over the sample coin; no assumption. -/
theorem sampled (n : Nat) (bad : Nat → Bool) (e : Nat) (many : e < (List.range n).countP bad)
    (t : Nat) : (List.range (n^t)).countP (fun coin => (baseDigits n t coin).all fun i => !bad i) ≤ (n-(e+1))^t := by
  have good : (List.range n).countP (fun i => !bad i) ≤ n - (e+1) := by
    have := count_not bad (List.range n)
    rw [List.length_range] at this
    omega
  rw [← hits.count (List.range (n^t)) (event := fun coin => ∀ i ∈ baseDigits n t coin, bad i = false) _ fun _ => by simp,
    baseDigits_all_good n t (bad · = false)]
  exact Nat.pow_le_pow_left (Nat.le_trans (Nat.le_of_eq (hits.count _ (fun i => !bad i) fun _ => by simp)) good) t

/-- The sample reads the coin modulo n^t: the coin's higher digits are not read. -/
theorem baseDigits_block (n : Nat) : ∀ (t k c : Nat), baseDigits n t (k * n^t + c) = baseDigits n t c
  | 0, _, _ => rfl
  | t+1, k, c => by
    rcases Nat.eq_zero_or_pos n with rfl | pos
    · simp [Nat.pow_succ]
    · have m : (k * n^(t+1) + c) % n = c % n := by
        rw [Nat.pow_succ,← Nat.mul_assoc,Nat.add_comm,Nat.add_mul_mod_self_right]
      have d : (k * n^(t+1) + c) / n = k * n^t + c / n := by
        rw [Nat.pow_succ,← Nat.mul_assoc,Nat.add_comm,Nat.add_mul_div_right _ _ pos,Nat.add_comm]
      simp only [baseDigits,m,d,baseDigits_block n t]

/-- **The sample, for a coin of any range.** A coin uniform below `coins` (a coin of w bits: 2^w) is
    read modulo n^t. If more than e of n reads fail, the coins whose t sampled reads all pass number at
    most (coins / n^t + 1)·(n − (e+1))^t: a share at most (1 − (e+1)/n)^t·(1 + n^t/coins). A COUNT over
    the sample coin; no assumption. -/
theorem sampled_any (n : Nat) (bad : Nat → Bool) (e : Nat) (many : e < (List.range n).countP bad)
    (t coins : Nat) :
    (List.range coins).countP (fun coin => (baseDigits n t coin).all fun i => !bad i) ≤
      (coins / n^t + 1) * (n-(e+1))^t := by
  have blocks : ∀ k : Nat, (List.range (k * n^t)).countP (fun coin => (baseDigits n t coin).all fun i => !bad i) ≤
      k * (n-(e+1))^t := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Nat.succ_mul,List.range_add,List.countP_append,List.countP_map,Nat.succ_mul]
      refine Nat.add_le_add ih (Nat.le_trans (Nat.le_of_eq (List.countP_congr fun c _ => ?_)) (sampled n bad e many t))
      simp [baseDigits_block]
  have pos : 0 < n^t := Nat.pow_pos (Nat.pos_of_ne_zero fun h => by subst h; simp at many)
  have le : coins ≤ (coins / n^t + 1) * n^t := by
    have := Nat.div_add_mod coins (n^t); have := Nat.mod_lt coins pos
    rw [Nat.succ_mul,Nat.mul_comm]; omega
  obtain ⟨extra,eq⟩ := Nat.exists_eq_add_of_le le
  refine Nat.le_trans ?_ (blocks _)
  rw [eq,List.range_add,List.countP_append]
  exact Nat.le_add_right _ _

end Constructions.ForcedReads
