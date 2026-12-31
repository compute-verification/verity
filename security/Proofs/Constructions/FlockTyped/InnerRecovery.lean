module

public import Proofs.Constructions.FlockTyped.InnerSound
public import Proofs.Constructions.FlockTyped.Counts.Finite
import security.Proofs.Finite
public import Proofs.Veil.Code
import Proofs.Constructions.FlockTyped.OpeningPhaseLaw
public import Proofs.Constructions.FlockTyped.ZkHonest
import Proofs.Core.Game.Basic

/-! Recover fixed pad vectors from a pair of arbitrary words. The prover
may choose the whole response Y after β. Unique decoding suffices. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Game Code ProximityGap
open scoped ENNReal NNReal

variable {F : Type} [Field F] [Fintype F] [DecidableEq F] {N k t : ℕ}

/-- For any saved table, two vectors can be fixed before the challenge.
Except with probability N/|F|, every response close to its β-combination
has the corresponding linear combination as its first k coefficients. -/
theorem recover_pads [NeZero N] [NeZero (k + t)] (dom : Fin N ↪ F)
    (fits : k + t ≤ N) (δ : ℝ≥0)
    (radius : δ ≤ relativeUniqueDecodingRadius (ReedSolomon.code dom (k + t) : Set (Fin N → F)))
    (U V : Fin N → F) :
    ∃ h μ : Fin k → F, prCoin (fun β : F => ∃ y : List F, y.length = k + t ∧
      Veil.Agree δ (fun j => U j + β * V j) (fun j => codeAt y (dom j)) ∧
      ¬ ∀ i : Fin k, y.getD i 0 = h i + β * μ i) ≤ (N : ℝ≥0∞) / Fintype.card F := by
  classical
  have encode (m : Fin (k + t) → F) :
      (fun j => codeAt (List.ofFn m) (dom j)) = Veil.enc dom m := funext fun j => codeAt_ofFn m (dom j)
  by_cases joint : jointAgreement (ReedSolomon.code dom (k + t) : Set (Fin N → F)) δ ![U, V]
  · obtain ⟨A, size, words, good⟩ := joint
    obtain ⟨a, ha⟩ := Veil.exists_enc dom (good 0).1
    obtain ⟨b, hb⟩ := Veil.exists_enc dom (good 1).1
    have hud := Veil.udr_bound dom fits δ radius
    have pos : (0 : ℝ) < N := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne N)
    have small : δ ≤ 1 := by
      rw [← NNReal.coe_le_coe, NNReal.coe_one]
      nlinarith
    refine ⟨Veil.head a, Veil.head b, ((prCoin_mono ?_).trans (le_of_eq prCoin_false)).trans zero_le⟩
    rintro β ⟨y, len, close, wrong⟩
    obtain ⟨m, rfl⟩ := exists_ofFn len
    rw [encode] at close
    have fixed : m = fun i => a i + β * b i := by
      refine Veil.agree_unique dom fits δ small hud close ?_
      rw [Veil.enc_add_mul, ha, hb]
      refine ⟨A, by simpa using size, fun j hj => ?_⟩
      have u : words 0 j = U j := by simpa using (Finset.mem_filter.mp ((good 0).2 hj)).2
      have v : words 1 j = V j := by simpa using (Finset.mem_filter.mp ((good 1).2 hj)).2
      simp only [u, v]
    apply wrong
    intro i
    rw [fixed, List.getD_eq_getElem?_getD, List.getElem?_ofFn, dite_eq_left (by omega)]
    rfl
  · refine ⟨0, 0, (prCoin_mono ?_).trans (Veil.prCoin_close_le dom δ radius ![U, V] joint)⟩
    rintro β ⟨y, len, close, _⟩
    obtain ⟨m, rfl⟩ := exists_ofFn len
    rw [encode] at close
    exact ⟨_, Veil.enc_mem dom m, close⟩

/-- One h works for every later batch and sealed value. If the batch is
false at h, there are at most N + 1 distinct β admitting a close response
that passes the dot product check. -/
theorem recover_batch [CharP F 2] [NeZero N] [NeZero (k + t)] (dom : Fin N ↪ F)
    (fits : k + t ≤ N) (δ : ℝ≥0)
    (radius : δ ≤ relativeUniqueDecodingRadius (ReedSolomon.code dom (k + t) : Set (Fin N → F)))
    (U V : Fin N → F) :
    ∃ h : Fin k → F, ∀ (elements : List F), elements.Nodup → ∀ (l : Affine F k) (τ : F),
      l.eval h ≠ 0 → hits elements (fun β => ∃ y : List F, y.length = k + t ∧
        Veil.Agree δ (fun j => U j + β * V j) (fun j => codeAt y (dom j)) ∧
        padDot l.coeff y = l.const + β * τ) ≤ N + 1 := by
  obtain ⟨h, μ, bound⟩ := recover_pads dom fits δ radius U V
  refine ⟨h, ?_⟩
  intro elements nodup l τ bad
  refine (hits.split elements ?_).trans (Nat.add_le_add (hits_of_prCoin elements nodup bound)
    (hits_padDot elements nodup l h μ τ bad))
  rintro β ⟨y, len, close, eq⟩
  by_cases ok : ∀ i : Fin k, y.getD i 0 = h i + β * μ i
  · exact Or.inr ⟨y, ok, eq⟩
  · exact Or.inl ⟨y, len, close, ok⟩

/-- Algebraic soundness of the masked inner check. The recovered pads
depend only on the table. Rows may depend on ε, τ on the batch, and Y on
β. Among q^(n+2) draws, at most (N+3)·q^(n+1) pass with a close response
but a false product or row. Sampling and authentication are separate. -/
theorem inner_algebraic [CharP F 2] [NeZero N] {S : Constraints}
    [NeZero (padCount S + innerPadding)] (dom : Fin N ↪ F) (fits : padCount S + innerPadding ≤ N)
    (δ : ℝ≥0) (radius : δ ≤ relativeUniqueDecodingRadius
      (ReedSolomon.code dom (padCount S + innerPadding) : Set (Fin N → F))) (U V : Fin N → F) :
    ∃ h : Fin (padCount S) → F, ∀ (elements : List F), elements.Nodup →
      ∀ (rows : F → List (Equation (Affine F (padCount S)))) (n : ℕ), 0 < n →
      (∀ ε, (rows ε).length = n) → (∀ ε, ∃ ρ σ, tripleRows (S := S) ε ρ σ ⊆ rows ε) →
      ∀ τ : F → (Fin n → F) → F,
        hits (Transfer.pairs (Transfer.pairs elements (draws elements n)) elements) (fun ((ε, γ), β) =>
          let l := batchRows (rows ε) (List.ofFn γ)
          (¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
            ∀ e ∈ rows ε, e.1.eval h = e.2.eval h)) ∧
          ∃ y : List F, y.length = padCount S + innerPadding ∧
            Veil.Agree δ (fun j => U j + β * V j) (fun j => codeAt y (dom j)) ∧
            padDot l.coeff y = l.const + β * τ ε γ) ≤ (N + 3) * elements.length ^ (n + 1) := by
  obtain ⟨h, recover⟩ := recover_batch dom fits δ radius U V
  refine ⟨h, ?_⟩
  intro elements nodup rows n pos size contains τ
  let pre := Transfer.pairs elements (draws elements n)
  let batch := fun w : F × (Fin n → F) => batchRows (rows w.1) (List.ofFn w.2)
  let bad := fun w : F × (Fin n → F) => (batch w).eval h = 0 ∧
    ¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
       ∀ e ∈ rows w.1, e.1.eval h = e.2.eval h)
  have first : hits pre bad ≤ 2 * elements.length ^ n := by
    unfold pre Transfer.pairs
    rw [hits.rows]
    exact hits_inner_rows elements nodup h rows n pos size contains
  have len : pre.length = elements.length ^ (n + 1) := by
    unfold pre Transfer.pairs
    rw [Common.length_product, length_draws, pow_succ']
  let late := fun w : (F × (Fin n → F)) × F =>
    (batch w.1).eval h ≠ 0 ∧ ∃ y : List F, y.length = padCount S + innerPadding ∧
      Veil.Agree δ (fun j => U j + w.2 * V j) (fun j => codeAt y (dom j)) ∧
      padDot (batch w.1).coeff y = (batch w.1).const + w.2 * τ w.1.1 w.1.2
  refine (hits.split _ (b := fun w => bad w.1) (c := late) ?_).trans ?_
  · rintro ⟨w, β⟩ ⟨wrong, passed⟩
    by_cases zero : (batch w).eval h = 0
    · exact .inl ⟨zero, wrong⟩
    · exact .inr ⟨zero, passed⟩
  rw [Transfer.pairs, hits.rows, sum_hits_const pre elements bad, hits.rows]
  refine (Nat.add_le_add (Nat.mul_le_mul_right _ first)
    (sum_le (g := fun _ => N + 1) pre ?_)).trans_eq ?_
  · intro w _
    by_cases zero : (batch w).eval h = 0
    · exact (hits.zero _ fun _ _ p => p.1 zero).le.trans (Nat.zero_le _)
    · exact (hits.mono _ fun _ p => p.2).trans (recover elements nodup (batch w) (τ w.1 w.2) zero)
  · rw [sum_const, len, pow_succ]
    ring

end Constructions.FlockTyped
