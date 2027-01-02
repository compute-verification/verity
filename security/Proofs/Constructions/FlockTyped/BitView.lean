module

public import Proofs.Constructions.FlockTyped.BitChannel
public import security.Proofs.Transmission

@[expose] public section
set_option autoImplicit false

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds Rounds.Execution Common
variable {A : Type}

/-- Use the same message peer as in the soundness reduction, with the
roles reversed. Here the public prover supplies the order, and fixed
widths determine when a challenge is complete. -/
def messageAuditor (ts : List Move) (q : Endpoint Party Bool A) :=
  messagePeer prover verifier (fun l n => receiveFixed l some n)
    (serve (fun _ _ => some []) ts 0 [[]]) (drawWidths ts) q

private theorem serve_empty (ts : List Move) (i : Nat) (xs : List Message) :
    serve (fun _ _ => some []) ts i xs = serve (fun _ _ => some []) ts 0 [[]] := by
  induction ts generalizing i xs with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      simp only [serve]
      exact congrArg (Endpoint.send verifier []) ((ih _ _).trans (ih _ _).symm)
    | draw =>
      simp only [serve]
      exact congrArg (Endpoint.recv verifier) (funext fun _ => (ih _ _).trans (ih _ _).symm)

theorem messageAuditor_send (ts : List Move) (q : Endpoint Party Bool A) :
    messageAuditor (.send :: ts) q = .recv prover fun m =>
      match runAgainst prover verifier (sendAll verifier m) q with
      | some (_,r) => messageAuditor ts r
      | none => .done () := by
  simp only [messageAuditor,serve,drawWidths,messagePeer,serve_empty ts 1]
  congr 1
  funext m
  cases runAgainst prover verifier (sendAll verifier m) q with
  | none => rfl
  | some pair => obtain ⟨_,_⟩ := pair; rfl

theorem messageAuditor_draw (n : Nat) (ts : List Move) (q : Endpoint Party Bool A) :
    messageAuditor (.draw n :: ts) q =
      match runAgainst prover verifier (receiveFixed verifier some n) q with
      | some (some d,r) => .send prover d (messageAuditor ts r)
      | _ => .done () := by
  simp only [messageAuditor,serve,drawWidths,messagePeer]
  cases runAgainst prover verifier (receiveFixed verifier some n) q with
  | none => rfl
  | some pair =>
    obtain ⟨_|m,_⟩ := pair
    · rfl
    simp only [serve_empty ts 0 ([[]] ++ [m])]

/-- The whole replies are independent of how consecutive challenge
bits are grouped. The peer may stop in either direction. -/
theorem offered_request (reply : Nat → Message → Option Message)
    (all ts : List Move) (ds xs : List Message) (bs : Message) (i : Nat)
    (q : Endpoint Party Bool A)
    (widths : ds.map List.length = drawWidths ts)
    (past : ∀ ys, (split all (xs ++ ys)).2.flatten = bs ++ (split ts ys).2.flatten) :
    offered prover verifier reply (request ts ds) q i bs =
      sentValues prover (connect prover verifier
        (serve (fun j ms => reply j (split all ms.tail).2.flatten) ts i ([] :: xs)) (messageAuditor ts q)).1 := by
  induction ts generalizing ds xs bs i q with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      have now : (split all xs).2.flatten = bs := by simpa [split] using past []
      simp only [request,offered,serve,List.tail_cons,now,messageAuditor_send]
      cases reply i bs with
      | none => rfl
      | some m =>
        simp only [connect,sentValues]
        cases runAgainst prover verifier (sendAll verifier m) q with
        | none => cases serve _ ts (i+1) ([] :: xs ++ [m]) <;> rfl
        | some pair =>
          obtain ⟨_,r⟩ := pair
          refine congrArg (m :: ·) (ih ds (xs ++ [m]) bs (i+1) r widths ?_)
          intro ys
          simpa only [List.append_assoc,List.singleton_append,split] using past (m :: ys)
    | draw n =>
      cases ds with
      | nil => contradiction
      | cons d ds =>
        simp only [List.map_cons,drawWidths,List.cons.injEq] at widths
        simp only [request,offered,serve,widths.1,messageAuditor_draw]
        cases runAgainst prover verifier (receiveFixed verifier some n) q with
        | none => rfl
        | some pair =>
          obtain ⟨_|m,r⟩ := pair
          · rfl
          rw [connect,ite_eq_left (by decide)]
          simp only [sentValues,List.filterMap_cons,ite_eq_right verifier_ne_prover]
          refine ih ds (xs ++ [m]) (bs ++ m) i r widths.2 ?_
          intro ys
          simpa only [List.append_assoc,List.singleton_append,split,List.flatten_cons] using past (m :: ys)

end Constructions.FlockTyped.Phase
