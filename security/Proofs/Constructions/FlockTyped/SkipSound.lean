import Proofs.Constructions.FlockTyped.LoopSound

/-! Soundness of the zerocheck's skip round for any prover: from a false claim about the constraints on the skip
nodes, whatever rows the prover sends before z, the two claims the skip round leaves are both true at few z. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Polynomial Verity

variable {F : Type} [Field F] [CharP F 2]

omit [CharP F 2] in
/-- A nonzero polynomial of degree at most d vanishes at no more than d distinct coins. -/
theorem hits_roots (elements : List F) (nodup : elements.Nodup) (q : F[X]) (nz : q ≠ 0) (d : ℕ)
    (deg : q.natDegree ≤ d) (P : F → Prop) (root : ∀ e, P e → q.eval e = 0) : hits elements P ≤ d := by
  classical
  unfold hits
  rw [List.countP_eq_length_filter, ← List.toFinset_card_of_nodup (nodup.filter _)]
  calc _ ≤ q.roots.toFinset.card := Finset.card_le_card fun e he => by
          rw [Multiset.mem_toFinset, mem_roots nz]
          exact root e (by simpa using (List.mem_filter.mp (List.mem_toFinset.mp he)).2)
    _ ≤ q.roots.card := Multiset.toFinset_card_le _
    _ ≤ q.natDegree := card_roots' _
    _ ≤ d := deg

omit [CharP F 2] in
theorem natDegree_fin_sum_le (f : Fin 64 → F[X]) (d : ℕ) (h : ∀ i, (f i).natDegree ≤ d) :
    (∑ i, f i).natDegree ≤ d :=
  natDegree_sum_le_of_forall_le _ _ fun i _ => h i

/-- **The skip round is sound.** The weights are polynomials W of degree at most 63, the indicators of 64 skip points
d; `other` at z is the evaluation of polynomials O of degree at most 63, and `vanishing` of polynomials V of degree at
most 127 that vanish on d. If the constraints' claim is false at some skip index k, then for any rows ab, c the
prover sends before z, the claim the skip round reads and the claim `dot other c` about c are both true at no more
than 127 values of z. -/
theorem skip_apart {n : ℕ} (elements : List F) (nodup : elements.Nodup) (d : Fin 64 → F) (W O V : Fin 64 → F[X])
    (hW : ∀ s, (W s).natDegree ≤ 63) (hWd : ∀ s k, (W s).eval (d k) = if k = s then 1 else 0)
    (hO : ∀ i, (O i).natDegree ≤ 63) (hV : ∀ i, (V i).natDegree ≤ 127) (hVd : ∀ i k, (V i).eval (d k) = 0)
    (x : Fin n → F) (az bz cz : ℕ → F)
    (false : ∃ k : Fin 64, (sum (2 ^ n) fun j => eqTable n x j * (az (k + 64 * j) * bz (k + 64 * j))) ≠
      sum (2 ^ n) fun j => eqTable n x j * cz (k + 64 * j))
    (ab c : Fin 64 → F) :
    hits elements (fun z =>
      skipRound (fun u v => ∑ i, u i * v i) (fun i => (V i).eval z) (fun i => (O i).eval z) ab c =
        (sum (2 ^ n) fun j => eqTable n x j *
          ((dot (fun s => (W s).eval z) fun s => az (s + 64 * j)) * dot (fun s => (W s).eval z) fun s => bz (s + 64 * j))) ∧
      (∑ i, (O i).eval z * c i) =
        sum (2 ^ n) fun j => eqTable n x j * dot (fun s => (W s).eval z) fun s => cz (s + 64 * j)) ≤ 127 := by
  classical
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  obtain ⟨k, hk⟩ := false
  let A : Fin 64 → Fin 64 → F := fun s t =>
    ∑ j ∈ Finset.range (2 ^ n), eqTable n x j * (az (s + 64 * j) * bz (t + 64 * j))
  let Cs : Fin 64 → F := fun s => ∑ j ∈ Finset.range (2 ^ n), eqTable n x j * cz (s + 64 * j)
  let Pp : F[X] := ∑ s, ∑ t, Polynomial.C (A s t) * (W s * W t)
  let Cp : F[X] := ∑ s, Polynomial.C (Cs s) * W s
  let Lc : F[X] := ∑ i, Polynomial.C (c i) * O i
  let Pc : F[X] := ∑ i, Polynomial.C (ab i + c i) * V i
  have evP : ∀ z, (sum (2 ^ n) fun j => eqTable n x j *
      ((dot (fun s => (W s).eval z) fun s => az (s + 64 * j)) * dot (fun s => (W s).eval z) fun s => bz (s + 64 * j))) =
        Pp.eval z := by
    intro z
    simp only [Pp, eval_finsetSum, eval_mul, eval_C, sum_eq, dot_fin, A, Finset.sum_mul, Finset.mul_sum]
    conv_rhs => rw [Finset.sum_comm]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  have evC : ∀ z, (sum (2 ^ n) fun j => eqTable n x j * dot (fun s => (W s).eval z) fun s => cz (s + 64 * j)) =
      Cp.eval z := by
    intro z
    simp only [Cp, eval_finsetSum, eval_mul, eval_C, sum_eq, dot_fin, Cs, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => by ring
  have evL : ∀ z, (∑ i, (O i).eval z * c i) = Lc.eval z := fun z => by
    simp only [Lc, eval_finsetSum, eval_mul, eval_C]
    exact Finset.sum_congr rfl fun i _ => by ring
  have evS : ∀ z, skipRound (fun u v => ∑ i, u i * v i) (fun i => (V i).eval z) (fun i => (O i).eval z) ab c =
      Pc.eval z + Lc.eval z := fun z => by
    simp only [skipRound, Pc, eval_finsetSum, eval_mul, eval_C, ← evL]
    exact congrArg (· + _) (Finset.sum_congr rfl fun i _ => mul_comm _ _)
  have degW2 : ∀ s t, (W s * W t).natDegree ≤ 127 := fun s t =>
    le_trans natDegree_mul_le (by have := hW s; have := hW t; omega)
  have dPp : Pp.natDegree ≤ 127 := natDegree_fin_sum_le _ _ fun s => natDegree_fin_sum_le _ _ fun t =>
    le_trans (natDegree_C_mul_le _ _) (degW2 s t)
  have dCp : Cp.natDegree ≤ 63 := natDegree_fin_sum_le _ _ fun s => le_trans (natDegree_C_mul_le _ _) (hW s)
  have dLc : Lc.natDegree ≤ 63 := natDegree_fin_sum_le _ _ fun i => le_trans (natDegree_C_mul_le _ _) (hO i)
  have dPc : Pc.natDegree ≤ 127 := natDegree_fin_sum_le _ _ fun i => le_trans (natDegree_C_mul_le _ _) (hV i)
  have atP : Pp.eval (d k) = A k k := by
    simp only [Pp, eval_finsetSum, eval_mul, eval_C, hWd, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte]
  have atC : Cp.eval (d k) = Cs k := by
    simp only [Cp, eval_finsetSum, eval_mul, eval_C, hWd, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte]
  have atPc : Pc.eval (d k) = 0 := by simp only [Pc, eval_finsetSum, eval_mul, hVd, mul_zero, Finset.sum_const_zero]
  have hAC : A k k ≠ Cs k := by simpa only [A, Cs, sum_eq] using hk
  by_cases same : Lc = Cp
  · refine hits_roots elements nodup (Pc + Lc - Pp) (fun h => hAC ?_) 127 ?_ _ fun z hz => ?_
    · have := congrArg (eval (d k)) h
      rw [eval_sub, eval_add, same, atPc, atC, atP, eval_zero] at this
      linear_combination -this
    · exact le_trans (natDegree_sub_le _ _) (max_le (le_trans (natDegree_add_le _ _)
        (max_le dPc (by omega))) dPp)
    · rw [eval_sub, eval_add, ← evS, hz.1, evP, sub_self]
  · refine hits_roots elements nodup (Lc - Cp) (sub_ne_zero.mpr same) 127 ?_ _ fun z hz => ?_
    · exact le_trans (natDegree_sub_le _ _) (max_le (by omega) (by omega))
    · rw [eval_sub, ← evL, hz.2, evC, sub_self]

end Constructions.FlockTyped
