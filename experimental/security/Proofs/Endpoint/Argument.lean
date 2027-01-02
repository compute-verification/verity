module

public import security.Proofs.Argument
public import security.Proofs.Endpoint.Input

@[expose] public section
set_option autoImplicit false
/-- Recover a challenge and the result of its request from a local tape
and incoming values. The result is absent on incomplete input or refusal. -/
def Verity.Endpoint.replayTape {L V C B X : Type} [DecidableEq L] (b : L)
    (read : B → C) (request : C → Verity.Endpoint L V (Option X)) (t : B × List V) :
    C × Option X :=
  (read t.1,(Verity.Endpoint.fromInputs b (request (read t.1)) t.2).join)

namespace Verity.Security
open Endpoint

/-- Replace structured challenges and received values by a private tape and
the stream delivered by the peer. The endpoint itself recovers the values,
even on an interrupted rerun. No parsing or honesty premise on the peer is
needed. Only challenges in the experiment need to round trip. -/
theorem KnowledgeSound.fromInputs {L V X Y C B S W : Type} [DecidableEq L]
    {a b : L} (ab : a ≠ b) (valid : C → Prop)
    (write : C → B) (read : B → C) (back : ∀ c, valid c → read (write c) = c)
    (request : C → Endpoint L V (Option X)) (test : C → X → Bool)
    (v : B → Endpoint L V Bool)
    (live : ∀ c, valid c → v (write c) = (request c >>= fun x => .done (x.any (test c))))
    (last : ∀ c, valid c → LastInput b (request c))
    {relation : S → W → Prop} {decode : S → List (C × Option X) → Option W}
    {within : Endpoint L V Y → S → (C × List C → Prop) → Prop}
    (onSupport : ∀ p s bad bad', (∀ r : C × List C, valid r.1 → (∀ c ∈ r.2, valid c) →
      (bad r ↔ bad' r)) → within p s bad → within p s bad')
    (h : KnowledgeSound relation id
      (fun p c _ => (c,(runAgainst a b (request c) p).bind Prod.fst))
      (fun _ t => t.2.any (test t.1) = true) (UsesDecoder decode) within) :
    KnowledgeSound relation id
      (recordTape a b (fun _ : S => v))
      (fun _ t => verifyTape b v t = true)
      (UsesDecoder fun x => decode x ∘ List.map (replayTape b read request))
      (fun p s bad => within p s (fun r => bad (Prod.map write (List.map write) r))) := by
  refine KnowledgeSound.encodeChallenges valid write (replayTape b read request) ?_ ?_ onSupport h
  · intro p c _ hc
    dsimp only [replayTape,recordTape]
    rw [back c hc,live c hc,(last c hc).read ab]
  · intro p c _ hc
    dsimp only [recordTape,verifyTape]
    rw [live c hc,(last c hc).verdict ab,runAgainst_bind]
    cases runAgainst a b (request c) p <;> rfl

end Verity.Security
