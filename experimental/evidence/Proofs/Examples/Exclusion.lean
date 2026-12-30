module

public import evidence.Proofs.Training.Transfer
public import evidence.Proofs.Training.Adaptive

/-! A numerical application to the existing one-period receiver.
    All prices, exception allowances and transfer premises are illustrative.
    The actual computation and its declaration can each vary across trials. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Example.Exclusion
open Accounting Learning Matrix

set_option exponentiation.threshold 512 in
/-- On 2^432 trials a learner hitting the price and accuracy target
    on more than 6 / 65536 of them is excluded under these hypotheses.
    A higher refusal rate can invalidate the unconditional exclusion. -/
theorem limit {Op : Nat → Type} {I J R Block L : Type}
    (eval : ∀ {i}, Op i → Bits i → Bool)
    (one E F : Trial 184 → Prop) (cost : Trial 184 → Nat)
    (C : Trial 184 → CircuitDescription Op) (τ : ∀ w, (C w).Trace)
    (exported : ∀ w, Fin 184 → (C w).Gate)
    (raw : Trial 184 → I → Bool) (prior : Trial 184 → R)
    (D : R → CircuitDescription Op) (x : ∀ a, Trial 184 → (D a).Trace)
    (reg : ∀ a, (D a).Gate → Bool) (blockOf : ∀ a, (D a).Gate → Fin 60)
    (choose : ∀ a, J → (D a).Gate)
    (M : Trial 184 → Block → Prop) (score : (Block → Prop) → Nat)
    (inputs : ∀ s, separate (fun z => E (s,z)) (fun z => raw (s,z)))
    (budget : ∀ s, possibilities (fun z => E (s,z)) (fun z => prior (s,z)) (2^2))
    (registered : ∀ s a z z', E (s,z) → E (s,z') → prior (s,z) = a → prior (s,z') = a →
      ∀ i, (D a).computed i = false → reg a i = true → x a (s,z) i = x a (s,z') i)
    (policy : ∀ a, (D a).policy (reg a) (blockOf a) 16 2 = true)
    (ops : ∀ a j, (D a).computed (choose a j) = true)
    (spot : ∀ w, E w → score (M w) ≤ 1)
    (recoverOutput : ∀ s, (∀ z, E (s,z) → score (M (s,z)) ≤ 1) →
      (fun z => let a := prior (s,z)
        Sum.elim (raw (s,z)) ((D a).evaluate eval (x a (s,z)) ∘ choose a)) ⟶[eval, (fun z => E (s,z)), (51+1)] (fun z => τ (s,z) ∘ exported (s,z)))
    (p : ∀ w, Placement (C w) L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (copies : ∀ w, Pebbling (p w)) (read : ∀ w, Readout ((p w).block devices ticks))
    (ok : ∀ w, F w → ∃ d, Requirements devices ticks (copies w) (read w) w.1 (τ w) d)
    (aux : Trial 184 → Bits 8)
    (determined : ∀ u v, F u → F v →
      incoming devices ticks.lower (copies u) (τ u) = incoming devices ticks.lower (copies v) (τ v) →
      aux u = aux v →
      read u ((C u).values ((p u).block devices ticks) (τ u)) =
        read v ((C v).values ((p v).block devices ticks) (τ v)) ∧
      (u.1 = v.1 → predict (τ u ∘ exported u) = predict (τ v ∘ exported v)))
    (missWork : hits (trials 184) (fun w => (one w ∧ cost w ≤ 1024) ∧ ¬E w) ≤ 2^416)
    (missLink : hits (trials 184) (fun w => (one w ∧ cost w ≤ 1024) ∧ ¬F w) ≤ 2^416)
    (refused : hits (trials 184) (fun w => ¬one w ∧ cost w ≤ 1024 ∧
      target (2^181) w.2 (predict (τ w ∘ exported w))) ≤ 2^416) :
    ¬prohibited (trials 184) (fun w f => cost w ≤ 1024 ∧ target (2^181) w.2 f)
      (6*2^416+1) True (fun w => predict (τ w ∘ exported w)) := by
  let y := fun w => τ w ∘ exported w
  have work := from_policy (eval := @eval) (Op := Op) (E := E) (y := y) (u := 51)
    raw prior D x reg blockOf choose M score inputs budget registered policy ops spot recoverOutput
  obtain ⟨_,frames,correct⟩ := channels p devices ticks copies τ Prod.fst read ok
  have link : commonRecord F (fun w => predict (y w)) (2^202*2^8) (2^24) := by
    apply from_replies _ (frames.pair (bits F aux)) _ correct
    · exact fun u v hu hv e => (determined u v hu hv (Prod.mk.inj e).1 (Prod.mk.inj e).2).1
    · exact fun u v hu hv e => (determined u v hu hv (Prod.mk.inj e).1 (Prod.mk.inj e).2).2
  exact exclude_cheap cost 1024 (2^181) (6*2^416+1) (2^416) work link
    missWork missLink refused (by decide) (by decide)

end Verity.Example.Exclusion
