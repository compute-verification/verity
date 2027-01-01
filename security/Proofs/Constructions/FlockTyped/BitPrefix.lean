module

public import Proofs.Constructions.EndpointPrefix
public import Proofs.Constructions.FlockTyped.BitLog

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds Game
open scoped ENNReal
variable {A : Type}

/-- Embed two ordinary endpoints in Core's network. All other labels
return immediately. -/
def peers (p : Endpoint Party Bool (Option Unit)) (q : Endpoint Party Bool A) :
    ∀ l : Party, Endpoint Party Bool (if l = prover then Option Unit else if l = verifier then A else Unit) :=
  fun l => if h : l = prover then by rw [ite_eq_left h]; exact p
    else if k : l = verifier then by rw [ite_eq_right h,ite_eq_left k]; exact q
    else .done (by rw [ite_eq_right h,ite_eq_right k]; exact ())

theorem peers_idle (p : Endpoint Party Bool (Option Unit)) (q : Endpoint Party Bool A)
    (l : Party) (h : l ≠ prover) (k : l ≠ verifier) : ∃ x, peers p q l = .done x := by
  simp [peers,h,k]


/-- For one adaptive auditor, a single simulator for the message view
across all supported witnesses gives one simulator for every runtime
prefix. The latter also returns the auditor's residual endpoint.
The scheduler and the delivery predicate are fixed by the auditor tape. -/
theorem bit_prefix_private {W Ω T : Type} (supported : W → Prop) (ts : List Move)
    (q : T → Endpoint Party Bool A) (tape : Ω → T)
    (f : W → Ω → Nat → List Message → Option Message) (real : W → PMF Ω)
    (ss : T → List Party) (guard : T → Delivery Party Bool → Bool)
    {sim : PMF (T × List (Party × Message))} {ε : ℝ≥0∞}
    (close : ∀ w, supported w → StatClose ε ((real w).map fun ω =>
      (tape ω, (connect prover verifier (serve (f w ω) ts 0 [[]])
        (messageAuditor ts (q (tape ω)))).1)) sim) :
    ∃ view : PMF (T × List (Delivery Party Bool) × Option (Endpoint Party Bool A)),
      ∀ w, supported w → StatClose ε ((real w).map fun ω =>
        let p := sendFrames (serve (f w ω) ts 0 [[]]) (drawWidths ts)
        let r := executePrefix (peers p (q (tape ω))) (ss (tape ω)) (guard (tape ω))
        (tape ω,r.1,some (r.2 verifier))) view := by
  let bits := sim.map fun x => (x.1, bitView ts (q x.1) x.2)
  refine ⟨bits.map fun x => (x.1, replayPair prover verifier (q x.1) (ss x.1) (guard x.1) x.2), ?_⟩
  intro w hw
  let net := fun ω => peers (sendFrames (serve (f w ω) ts 0 [[]]) (drawWidths ts)) (q (tape ω))
  exact prefix_private prover verifier net q tape ss guard (fun _ => rfl)
    (fun _ => peers_idle _ _) (bit_private q tape (f w) (close w hw))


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
