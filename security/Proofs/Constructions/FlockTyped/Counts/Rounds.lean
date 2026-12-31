module

public import Proofs.Constructions.FlockTyped.Counts.Draws

/-! The counting core of soundness for any prover, over rounds of coins: a held claim that starts false and ends true
turns true at some round (`flip`), where its message and the claim before read only the earlier coins, so the round's
coin is one of few values (`hits_coin`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {E A M : Type} {n : ℕ}

/-- **The counting core.** Over the draws of n coins from `elements`: the claim `held r i` the verifier holds after
round i (none once a message is missing) moves by `next` at the prover's message `sent r i` and the coin; the true
claim `truth r i` moves by `next` at the honest message. The held and true claims and both messages of round i read
only the coins before it (`fixed`, the order); from two different claims `next` agrees at no more than b coins. Then
the draws on which the held claim starts false and ends true number at most b·|elements|^(n−1) for each round. -/
theorem rounds_sound (elements : List E) (b : ℕ) (held : (Fin n → E) → ℕ → Option A) (truth : (Fin n → E) → ℕ → A)
    (sent : (Fin n → E) → Fin n → Option M) (honest : (Fin n → E) → Fin n → M) (next : Fin n → A → M → E → A)
    (step : ∀ r (i : Fin n), held r (i + 1) = (held r i).bind fun a => (sent r i).map fun m => next i a m (r i))
    (moves : ∀ r (i : Fin n), truth r (i + 1) = next i (truth r i) (honest r i) (r i))
    (fixed : ∀ (i : Fin n) r r', (∀ j : Fin n, j.val < i.val → r j = r' j) →
      held r i = held r' i ∧ sent r i = sent r' i ∧ truth r i = truth r' i ∧ honest r i = honest r' i)
    (apart : ∀ (i : Fin n) (a a' : A) (m m' : M), a ≠ a' → hits elements (fun e => next i a m e = next i a' m' e) ≤ b) :
    hits (draws elements n) (fun r => held r 0 ≠ some (truth r 0) ∧ held r n = some (truth r n)) ≤
      ((List.finRange n).map fun _ => b * elements.length ^ (n - 1)).sum := by
  let bad := fun (i : Fin n) r (e : E) => ∃ a m, held r i = some a ∧ sent r i = some m ∧ a ≠ truth r i ∧
    next i a m e = next i (truth r i) (honest r i) e
  refine Nat.le_trans (hits.mono _ (b := fun r => ∃ i ∈ List.finRange n, bad i r (r i)) ?_)
    (hits.union _ _ _ _ fun i _ => hits_coin elements b n i (bad i) ?_ ?_)
  · rintro r ⟨start, last⟩
    obtain ⟨i, lt, off, on⟩ := flip (fun i => held r i = some (truth r i)) n start last
    have e := (step r ⟨i, lt⟩).symm.trans (on.trans (congrArg some (moves r ⟨i, lt⟩)))
    obtain ⟨a, ha, e⟩ := Option.bind_eq_some_iff.mp e
    obtain ⟨m, hm, eq⟩ := Option.map_eq_some_iff.mp e
    exact ⟨⟨i, lt⟩, List.mem_finRange _, a, m, ha, hm, fun h => off (ha.trans (congrArg some h)), eq⟩
  · intro r r' agree
    obtain ⟨h₁, h₂, h₃, h₄⟩ := fixed i r r' agree
    simp only [bad, h₁, h₂, h₃, h₄]
  · intro r
    by_cases ok : ∃ a m, held r i = some a ∧ sent r i = some m ∧ a ≠ truth r i
    · obtain ⟨a, m, ha, hm, ne⟩ := ok
      refine Nat.le_trans (hits.mono elements fun e ⟨a', m', ha', hm', _, eq⟩ => ?_) (apart i a _ m (honest r i) ne)
      rw [ha] at ha'; rw [hm] at hm'; cases ha'; cases hm'; exact eq
    · rw [hits.zero elements fun e _ ⟨a, m, ha, hm, ne, _⟩ => ok ⟨a, m, ha, hm, ne⟩]
      exact Nat.zero_le _

end Constructions.FlockTyped
