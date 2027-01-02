module

public import constructions.Common.Count
public import security.Proofs.Argument
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Tactic.Ring
public import Mathlib.Analysis.SpecialFunctions.Exp

/-! A fresh draw and n reruns drawn alike: the draws on which the fresh one is in an event and no rerun is number a
share p(1−p)ⁿ ≤ 1/(e·n) (`fresh_alone`); over D events, a share D/(e·n) (`fresh_alone_any`). -/

@[expose] public section
set_option autoImplicit false
namespace Verity
open Constructions.Common (hits_map sum_two hits_compl hits_all_good seqs length_seqs)

variable {A : Type}

/-- p(1−p)ⁿ·e·n ≤ 1 at p = k/N, in counts: k(N−k)ⁿ·e·n ≤ Nⁿ⁺¹. -/
theorem share_le (k N n : ℕ) (le : k ≤ N) (pos : 0 < n) :
    ((k : ℝ) * ((N : ℝ) - k) ^ n) * (Real.exp 1 * n) ≤ (N : ℝ) ^ (n + 1) := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · obtain rfl : k = 0 := by omega
    simp
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set p : ℝ := k / N with hp
  have p0 : 0 ≤ p := by positivity
  have p1 : p ≤ 1 := by rw [hp, div_le_one N0]; exact_mod_cast le
  have kp : (k : ℝ) = p * N := by rw [hp]; field_simp
  have lhs : ((k : ℝ) * ((N : ℝ) - k) ^ n) * (Real.exp 1 * n) =
      (p * (1 - p) ^ n * (Real.exp 1 * n)) * (N : ℝ) ^ (n + 1) := by
    rw [kp, show (N : ℝ) - p * N = N * (1 - p) by ring, mul_pow]; ring
  rw [lhs]
  refine mul_le_of_le_one_left (by positivity) ?_
  have one : (1 - p) ^ n ≤ Real.exp (-(p * n)) := by
    rw [show -(p * n) = n * (-p) by ring, Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp (-p)]) n
  have top : p * n * Real.exp (-(p * n)) * Real.exp 1 ≤ 1 := by
    have := Real.add_one_le_exp (p * n - 1)
    rw [mul_assoc, ← Real.exp_add]
    have e : Real.exp (-(p * n) + 1) * Real.exp (p * n - 1) = 1 := by rw [← Real.exp_add]; simp
    have pos' : 0 < Real.exp (-(p * n) + 1) := Real.exp_pos _
    nlinarith
  calc p * (1 - p) ^ n * (Real.exp 1 * n) ≤ p * Real.exp (-(p * n)) * (Real.exp 1 * n) := by
        gcongr
    _ = p * n * Real.exp (-(p * n)) * Real.exp 1 := by ring
    _ ≤ 1 := top

/-- The fresh draw in O and no rerun in O: |O|·|not O|ⁿ of the draws. -/
theorem hits_fresh_alone (X : List A) (O : A → Prop) (n : ℕ) :
    hits (Transfer.pairs X (seqs X n)) (fun d => O d.1 ∧ ∀ y ∈ d.2, ¬O y) =
      hits X O * hits X (fun a => ¬O a) ^ n := by
  unfold Transfer.pairs
  rw [hits.rows]
  have := sum_two O (fun a => hits (seqs X n) fun l => O a ∧ ∀ y ∈ l, ¬O y) (hits X (fun a => ¬O a) ^ n) 0 X
    (fun a _ h => by simp only [h, true_and]; exact hits_all_good X (fun a => ¬O a) n)
    (fun a _ h => hits.zero _ fun _ _ g => h g.1)
  simpa using this

/-- **The fresh draw alone in an event**: at most a share 1/(e·n) of the draws. -/
theorem fresh_alone (X : List A) (O : A → Prop) (n : ℕ) (pos : 0 < n) :
    (hits (Transfer.pairs X (seqs X n)) (fun d => O d.1 ∧ ∀ y ∈ d.2, ¬O y) : ℝ) * (Real.exp 1 * n) ≤
      (Transfer.pairs X (seqs X n)).length := by
  have len : (Transfer.pairs X (seqs X n)).length = X.length ^ (n + 1) := by
    simp [Transfer.pairs, List.length_flatMap, length_seqs, pow_succ, Nat.mul_comm]
  have compl := hits_compl X O
  rw [hits_fresh_alone, len]
  have := share_le (hits X O) X.length n (by omega) pos
  rw [show ((X.length : ℝ) - hits X O) = (hits X (fun a => ¬O a) : ℕ) by
    rw [← compl]; push_cast; ring] at this
  push_cast
  exact this

/-- **Over D events**: if each event draw is the fresh draw alone in one of D events, the event draws are at most a
    share D/(e·n). -/
theorem fresh_alone_any (X : List A) (n D : ℕ) (pos : 0 < n) (O : ℕ → A → Prop) (L : A × List A → Prop)
    (cover : ∀ d ∈ Transfer.pairs X (seqs X n), L d → ∃ q < D, O q d.1 ∧ ∀ y ∈ d.2, ¬O q y) :
    (hits (Transfer.pairs X (seqs X n)) L : ℝ) ≤ D / (Real.exp 1 * n) * (Transfer.pairs X (seqs X n)).length := by
  set W := Transfer.pairs X (seqs X n)
  have en : 0 < Real.exp 1 * n := by positivity
  have sub : hits W L ≤ hits W fun d => ∃ q ∈ List.range D, O q d.1 ∧ ∀ y ∈ d.2, ¬O q y :=
    hits.mono_mem W fun d m h => by
      obtain ⟨q, lt, h⟩ := cover d m h
      exact ⟨q, List.mem_range.mpr lt, h⟩
  have un := hits.union W (List.range D) (fun q d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y)
    (fun q => hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y) fun _ _ => le_refl _
  have each : ∀ q, (hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y : ℝ) ≤ W.length / (Real.exp 1 * n) := fun q =>
    (le_div_iff₀ en).mpr (fresh_alone X (O q) n pos)
  have sum : ((((List.range D).map fun q => hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y).sum : ℕ) : ℝ) ≤
      D * (W.length / (Real.exp 1 * n)) := by
    rw [Nat.cast_list_sum, List.map_map]
    have := List.sum_le_length_nsmul (((List.range D).map fun q => hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y).map
      (Nat.cast : ℕ → ℝ)) (W.length / (Real.exp 1 * n)) (by simp only [List.mem_map]; rintro _ ⟨_, ⟨q, -, rfl⟩, rfl⟩; exact each q)
    simpa [List.map_map] using this
  calc (hits W L : ℝ) ≤ (hits W fun d => ∃ q ∈ List.range D, O q d.1 ∧ ∀ y ∈ d.2, ¬O q y : ℕ) := by exact_mod_cast sub
    _ ≤ _ := by exact_mod_cast un
    _ ≤ D * (W.length / (Real.exp 1 * n)) := sum
    _ = D / (Real.exp 1 * n) * W.length := by ring

/-- In one trial the verifier challenge and the extractor seed may be
correlated. Use the challenge from a fresh trial, and seeds from n other
trials. Either the fresh trial already failed, or it was the only one
whose extraction would have succeeded. -/
theorem independent_trials (X : List A) (accepts finds : A → Prop) (n : ℕ) (pos : 0 < n) :
    let batches := seqs X n
    let draws := Transfer.pairs X batches
    (hits draws (fun r => accepts r.1 ∧ ∀ y ∈ r.2, ¬ finds y) : ℝ) ≤
      (hits X (fun t => accepts t ∧ ¬ finds t) : ℝ) * batches.length +
        draws.length / (Real.exp 1 * n) := by
  intro batches draws
  let bad := fun t => accepts t ∧ ¬ finds t
  have first : hits draws (fun r => bad r.1) ≤ hits X bad * batches.length :=
    hits.sequential X batches bad _ (Nat.le_refl _) (fun _ h => h)
      (fun _ h => le_of_eq (hits.all _ fun _ _ => h))
  have alone := (le_div_iff₀ (by positivity : 0 < Real.exp 1 * n)).mpr (fresh_alone X finds n pos)
  have cover : hits draws (fun r => accepts r.1 ∧ ∀ y ∈ r.2, ¬ finds y) ≤
      hits X bad * batches.length +
        hits draws (fun r => finds r.1 ∧ ∀ y ∈ r.2, ¬ finds y) := by
    refine le_trans (hits.split _ ?_) (Nat.add_le_add_right first _)
    intro r h
    by_cases yes : finds r.1
    · exact .inr ⟨yes,h.2⟩
    · exact .inl ⟨h.1,yes⟩
  exact le_trans (by exact_mod_cast cover :
    (hits draws (fun r => accepts r.1 ∧ ∀ y ∈ r.2, ¬ finds y) : ℝ) ≤
    (hits X bad : ℝ) * batches.length +
      (hits draws (fun r => finds r.1 ∧ ∀ y ∈ r.2, ¬ finds y) : ℝ)) (add_le_add_right alone _)

/-- Equally sized conditional trials. Only the average of the additional
errors over the base draw is charged. Multiplicities are preserved. -/
theorem hits.mixture {I B : Type} (bases : List I) (trials : List A) (send : I → A → B)
    (bad : B → Prop) (ε : ℝ) (extra : I → ℝ)
    (few : ∀ r, (hits trials (fun z => bad (send r z)) : ℝ) ≤ (ε + extra r) * trials.length) :
    let joint := bases.flatMap fun r => trials.map (send r)
    (hits joint bad : ℝ) ≤ (ε + (bases.map extra).sum / bases.length) * joint.length := by
  intro joint
  have total : (hits joint bad : ℝ) ≤ (ε * bases.length + (bases.map extra).sum) * trials.length := by
    unfold joint
    induction bases with
    | nil => simp [hits]
    | cons r bases ih =>
      simp only [List.flatMap_cons, Constructions.Common.hits_append, List.length_cons,
        List.map_cons, List.sum_cons, hits_map, Nat.cast_add, Nat.cast_one]
      refine (add_le_add (few r) ih).trans (le_of_eq ?_)
      ring
  refine total.trans (le_of_eq ?_)
  have len : joint.length = bases.length * trials.length := by
    simp [joint,List.length_flatMap,List.map_const']
  rw [len,Nat.cast_mul,← mul_assoc,add_mul ε _ (bases.length : ℝ)]
  by_cases empty : bases = []
  · simp [empty]
  rw [div_mul_cancel₀ _ (by exact_mod_cast (List.length_pos_iff.mpr empty).ne')]

namespace Security
variable {C T P W S : Type}

/-- Independent extraction from a joint knowledge bound. Each batch starts
from the original peer. Its decoder may fail but never returns a wrong witness.
The extractor stops at the first successful batch. Its seed is independent
of the live challenge even if the original experiment shared randomness. -/
theorem KnowledgeSound.independent
    {relation : S → W → Prop} {run : P → C → S → T} {accepts : S → T → Prop}
    {decode : S → List T → Option W} {within : P → S → (C × List C → Prop) → Prop}
    (valid : ∀ x ts w, decode x ts = some w → relation x w)
    (trials : List (C × List C)) (n : ℕ) (pos : 0 < n)
    (h : KnowledgeSound relation id run accepts (UsesDecoder decode) within) :
    let batches := seqs trials n
    let draws := Transfer.pairs trials batches
    KnowledgeSound relation id run accepts
      (fun E => E = fun x => Extractor.retry (fun seed : List C => Extractor.rerunAll seed (decode x)))
      (fun p x bad => ∀ ε : ℝ,
        (∀ event, within p x event → (hits trials event : ℝ) ≤ ε * trials.length) →
        (hits draws (fun r => bad (r.1.1,r.2.map Prod.snd)) : ℝ) ≤
          (ε + 1 / (Real.exp 1 * n)) * draws.length) := by
  intro batches draws
  refine ⟨_,rfl,fun p x ε count => ?_⟩
  let play := fun c => run p c x
  let found := fun r : C × List C => ∃ w, decode x (r.2.map play) = some w ∧ relation x w
  have bound := count _ (usesDecoder_iff.mp h p x)
  have len : draws.length = trials.length * batches.length := by
    simp [draws,Transfer.pairs,List.length_flatMap,List.map_const']
  rw [add_mul,div_mul_eq_mul_div,one_mul,show ε * draws.length = ε * trials.length * batches.length by
    rw [len,Nat.cast_mul,mul_assoc]]
  refine le_trans ?_ (le_trans (independent_trials trials (fun r => accepts x (play r.1)) found n pos)
    (add_le_add_left (mul_le_mul_of_nonneg_right bound (Nat.cast_nonneg _)) _))
  apply Nat.cast_le.mpr
  apply hits.mono
  rintro ⟨r,rs⟩ ⟨ok,failed⟩
  refine ⟨ok,?_⟩
  simp only [Extractor.extract_retry,List.findSome?_map,Function.comp_def,Extractor.extract_rerunAll,id_eq] at failed
  intro y hy
  let answer := fun z : C × List C => decode x (z.2.map play)
  cases out : rs.findSome? answer with
  | none =>
    rintro ⟨w,got,_⟩
    cases (List.findSome?_eq_none_iff.mp out y hy).symm.trans got
  | some w =>
    obtain ⟨z,_,eq⟩ := List.exists_of_findSome?_eq_some out
    exact absurd ⟨w,out,valid _ _ _ eq⟩ failed

end Security
end Verity
