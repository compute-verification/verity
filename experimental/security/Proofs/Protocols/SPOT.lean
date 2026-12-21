import verity.runtime.Laws
import security.Definitions.Protocols.SPOT
import security.Proofs.Causality
import security.Properties.SPOT

/-! M is the set of incorrect blocks on the common declared assignment.
    Bind M before sampling. The circuit and the rest of the conversation
    can depend on the challenge. -/
set_option autoImplicit false
namespace Verity.Security
variable {H : Type}

/-- Count independent continuations at each history. Repetition encodes
    weights. The sample, later messages and verdict may all depend on h.
    Use the original list of runs, including refusals and aborts. -/
theorem sampling {R B : Type} (histories : List H) (coins : List R)
    (M : H × R → B → Prop) (one : H × R → Prop)
    (miss : H × R → (B → Prop) → Prop) (k : Nat)
    (early : Prod.fst ⟶[∞,0] M)
    (detected : ∀ w, one w → miss w (M w))
    (rate : ∀ h bad, (∃ b, bad b) → hits coins (fun r => miss (h,r) bad) ≤ k) :
    hits (histories.flatMap fun h => coins.map (Prod.mk h))
      (fun w => one w ∧ ∃ b, M w b) ≤ histories.length * k := by
  obtain ⟨bad,eq⟩ := early.factor
  induction histories with
  | nil => simp [hits]
  | cons h hs ih =>
    have step : hits coins (fun r => one (h,r) ∧ ∃ b, M (h,r) b) ≤ k := by
      by_cases has : ∃ b, bad h b
      · refine Nat.le_trans (hits.mono coins ?_) (rate h (bad h) has)
        intro r ok
        have e := detected (h,r) ok.1
        rw [eq (h,r)] at e
        exact e
      · have none (r : R) : ¬ ∃ b, M (h,r) b := by rw [eq]; exact has
        simp [hits,none]
    rw [List.flatMap_cons, List.length_cons, Nat.succ_mul, Nat.add_comm _ k]
    unfold hits at *
    rw [List.countP_append, List.countP_map]
    exact Nat.add_le_add step ih

theorem sampling_bound {R B : Type} (hs : List H) (rs : List R)
    (M : H × R → B → Prop) (one : H × R → Prop)
    (miss : H × R → (B → Prop) → Prop) (k : Nat) :
    Sampling hs rs M one miss k := sampling hs rs M one miss k

end Verity.Security

namespace Verity.Properties
open Exchange

theorem spot_order {I : Exchange.Inputs} {S : Type} {a n b : Nat}
    (commit : Expr (Bits a → I prover → Message n))
    (derive : Expr (Bits a → Bits n → Bits b → Option S))
    (prior : Exchange.Builder I verifier) : SPOT commit derive prior := by
  change _ ∧ _ ∧ ((derive.needs ++ [_]) ++ [_]) ++ [_] = _ ∧ _
  refine ⟨rfl, by simp, by simp [List.append_assoc], ?_⟩
  intro h
  change (((derive <*> _) <*> _) <*> _).run h = _
  simp only [Expr.run_apply, Option.bind_assoc]
  let read (w i : Nat) : Option (Bits w) := lookup h ⟨i,w⟩
  change (do
    let f ← derive.run h
    let stageOneChallenge ← lookup h ⟨prior.messages.size,a⟩
    let commitment ← read n (prior.messages.push _).size
    let stageTwoChallenge ← read b ((prior.messages.push _).push _).size
    return f stageOneChallenge commitment stageTwoChallenge) = _
  simp only [Array.size_push]
  rfl

end Verity.Properties
