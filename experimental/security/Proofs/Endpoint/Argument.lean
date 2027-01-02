module

public import security.Proofs.Argument
public import security.Proofs.Endpoint.Input

public section
set_option autoImplicit false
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
    {relation : S → W → Prop}
    {within : Endpoint L V Y → S → (C × List C → Prop) → Prop}
    (onSupport : ∀ p s bad bad', (∀ r : C × List C, valid r.1 → (∀ c ∈ r.2, valid c) →
      (bad r ↔ bad' r)) → within p s bad → within p s bad')
    (h : KnowledgeSound relation id
      (fun p c _ => (c,(runAgainst a b (request c) p).bind Prod.fst))
      (fun _ t => t.2.any (test t.1) = true) QueriesSeed within) :
    KnowledgeSound relation id
      (fun p bs _ => (bs,incoming a b (v bs) p))
      (fun _ t => (Endpoint.fromInputs b (v t.1) t.2).getD false = true)
      QueriesSeed (fun p s bad => within p s (fun r => bad (Prod.map write (List.map write) r))) := by
  let restore (t : B × List V) :=
    (read t.1,(Endpoint.fromInputs b (request (read t.1)) t.2).join)
  refine KnowledgeSound.encodeChallenges valid write read restore back ?_ ?_ onSupport h
  · intro p c _ hc
    dsimp only [restore]
    rw [back c hc,live c hc,(last c hc).read ab]
  · intro p c _ hc
    dsimp only
    rw [live c hc,(last c hc).verdict ab,runAgainst_bind]
    cases runAgainst a b (request c) p <;> rfl

end Verity.Security
