import constructions.ForcedReads.Sound
import constructions.Common.Count

/-! Count the closing challenges that can miss a given number of incorrect reads. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.Security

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

theorem view_append (rest : List (List Nat)) (events : List Event) (ms : List (List Nat)) (v0 v : View)
    (parsed : view events ms v0 = some (v,[])) : view events (ms ++ rest) v0 = some (v,rest) := by
  fun_induction view events ms v0 with
  | case1 ms v0 => simp only [Option.some.injEq,Prod.mk.injEq] at parsed; simp [view,parsed.1,parsed.2]
  | case2 j es c σ ms v0 ih => simpa [view] using ih parsed
  | case3 j es σ ms v0 ih => simpa [view] using ih parsed
  | case4 es j s h ms v0 ih =>
    cases hc : v0.data.lookup j with
    | none => simp [hc] at parsed
    | some c =>
      cases hk : v0.keys.lookup j with
      | none => simp [hc,hk] at parsed
      | some σ => simpa [view,hc,hk] using ih c σ (by simpa [hc,hk] using parsed)
  | case5 => simp at parsed

/-- **The sample, on the verifier's check.** The events' messages ms are fixed before the sample coin
    (`messages_fixed`, for any prover). If more than e of their n reads have no opening under which the
    read's relation holds, the check passes, for some openings sent after the coin, on at most
    (n − (e+1))^t of the n^t sample coins. The reads the coin does not pick are bounded through this
    count and nothing else. A COUNT over the sample coin; no assumption. The coin is a number below
    n^t; the graph's coin turn carries it when its width (`Widths.coin`) holds n^t. -/
theorem sample_catches (S : Scheme) (t : Nat) (sample : S.sample = fun coin n => baseDigits n t coin) (events : List Event)
    (ms : List (List Nat)) (v : View) (parsed : view events ms {} = some (v,[])) (e : Nat)
    (many : e < hits (List.range v.reads.length) fun i =>
      ¬ ∃ r B salt, v.reads[i]? = some r ∧ r.Holds S B salt) :
    hits (List.range (v.reads.length^t)) (fun coin => ∃ ws, accepts S events (ms ++ [[coin],ws]) = true) ≤
      (v.reads.length - (e+1))^t := by
  classical
  let bad (i : Nat) : Bool := decide (¬ ∃ r B salt, v.reads[i]? = some r ∧ r.Holds S B salt)
  have many' : e < (List.range v.reads.length).countP bad := by
    rwa [hits.count _ bad fun i => by simp [bad]] at many
  refine Nat.le_trans (hits.mono _ fun coin ⟨ws,ok⟩ => ?_) (Nat.le_trans (Nat.le_of_eq
    (hits.count _ (fun coin => (baseDigits v.reads.length t coin).all fun i => !bad i) fun _ => Iff.rfl))
    (sampled _ bad e many' t))
  obtain ⟨v',coin',ws',eq,holds⟩ := accepts_holds S events _ ok
  rw [view_append _ _ _ _ _ parsed] at eq
  cases eq
  rw [sample] at holds
  exact List.all_eq_true.mpr fun i mem => by simpa [bad] using holds i mem

end Constructions.ForcedReads
