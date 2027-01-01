module

public import Proofs.Constructions.EndpointPrefix
public import Proofs.Constructions.FlockTyped.BitLog

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

/-- Forget prover bit values after applying the runtime's refusal rule. -/
def publicPrefix (ss : List Party) (guard : Delivery Party Bool → Bool) (log : List (Party × Bool)) :=
  (permitted ss guard (log.map (between verifier prover))).map (fun e => publicBit (e.src,e.value))

private theorem publicPrefix_cons (s : Party) (ss : List Party) (guard : Delivery Party Bool → Bool)
    (x : Party × Bool) (xs : List (Party × Bool)) :
    publicPrefix (s :: ss) guard (x :: xs) =
      if decide (s = x.1) && guard (between verifier prover x) then
        publicBit x :: publicPrefix ss guard xs else [] := by
  simp only [publicPrefix,permitted,List.map_cons,List.zip_cons_cons,List.takeWhile_cons]
  rw [show (between verifier prover x).src = x.1 from rfl]
  split <;> rfl

/-- Exact condition for *all* two-party logs. Necessity already holds
for one offered prover bit. A guard that admits only one value makes
the length of the delivered prefix reveal that bit. -/
theorem publicPrefix_iff (guard : Delivery Party Bool → Bool) :
    (∀ ss (xs ys : List (Party × Bool)),
      (∀ e ∈ xs, e.1 = prover ∨ e.1 = verifier) →
      (∀ e ∈ ys, e.1 = prover ∨ e.1 = verifier) →
      xs.map publicBit = ys.map publicBit →
      publicPrefix ss guard xs = publicPrefix ss guard ys) ↔
    guard ⟨prover,verifier,false⟩ = guard ⟨prover,verifier,true⟩ := by
  constructor
  · intro h
    have one := h [prover] [(prover,false)] [(prover,true)] (by simp) (by simp) rfl
    simp only [publicPrefix_cons,between,Ne.symm verifier_ne_prover,ite_false,
      decide_true, Bool.true_and] at one
    cases a : guard ⟨prover,verifier,false⟩ <;> cases b : guard ⟨prover,verifier,true⟩ <;>
      simp [a,b] at one ⊢
  · intro blind ss
    induction ss with
    | nil => intros; rfl
    | cons s ss ih =>
      rintro (_|⟨⟨a,x⟩,xs⟩) (_|⟨⟨b,y⟩,ys⟩) left right eq
      · rfl
      · contradiction
      · contradiction
      rw [List.forall_mem_cons] at left right
      obtain ⟨sa,left⟩ := left
      obtain ⟨sb,right⟩ := right
      obtain ⟨first,rest⟩ := List.cons.inj eq
      rw [publicPrefix_cons,publicPrefix_cons,first,ih xs ys left right rest]
      by_cases ha : a = prover <;> by_cases hb : b = prover <;>
        simp [publicBit,ha,hb] at first
      · subst a b
        cases x <;> cases y <;> simp [between,Ne.symm verifier_ne_prover,blind]
      · subst y
        rw [show a = verifier from sa.resolve_left ha,show b = verifier from sb.resolve_left hb]

end Constructions.FlockTyped.Phase
