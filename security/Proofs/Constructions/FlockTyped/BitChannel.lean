module

public import constructions.FlockTyped.BitChannel
public import security.Proofs.Endpoint.Framing
public import Proofs.Constructions.FlockTyped.Channel

@[expose] public section
set_option autoImplicit false

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

local notation "Frames" => List (Endpoint Party Bool (Option Message))

theorem request_total (ts : List Move) (ds ms : List Message)
    (nd : ds.length = drawCount ts) (nm : ms.length = sendCount ts) :
    fromInputs prover (request ts ds) ms = some true := by
  induction ts generalizing ds ms with
  | nil =>
    cases ms
    · rfl
    · contradiction
  | cons t ts ih =>
    cases t with
    | draw n =>
      rw [drawCount_draw] at nd
      cases ds with
      | nil => simp at nd
      | cons d ds => rw [request,fromInputs,ite_eq_left rfl]; exact ih ds _ (Nat.succ.inj nd) nm
    | send =>
      rw [sendCount_send] at nm
      cases ms with
      | nil => simp at nm
      | cons m ms => rw [request,fromInputs,ite_eq_left rfl]; exact ih _ ms nd (Nat.succ.inj nm)

/-- Only the positions of the challenges matter. Their values arrive
from the other endpoint, including in every extractor rerun. -/
def blankRequest (ts : List Move) := request ts (List.replicate (drawCount ts) [])

theorem supply_blankRequest (ts : List Move) (ds : List Message) :
    supply false (blankRequest ts) ds = request ts ds := by
  induction ts generalizing ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      simp only [blankRequest,drawCount_send,request,supply]
      exact congrArg (Endpoint.recv prover) (funext fun _ => ih ds)
    | draw n =>
      cases ds with
      | nil => simp only [blankRequest,drawCount_draw,List.replicate_succ,request,supply]
      | cons d ds =>
        simp only [blankRequest,drawCount_draw,List.replicate_succ,request,supply]
        exact congrArg (Endpoint.send prover d) (ih ds)

theorem blankRequest_last (ts : List Move) (last : ts = [] ∨ ∃ pre, ts = pre ++ [.send]) :
    LastInput prover (blankRequest ts >>= fun x => .done (some x)) := by
  rcases last with rfl | ⟨pre,rfl⟩
  · trivial
  suffices ∀ us, let p := blankRequest (us ++ [.send]) >>= fun x => .done (some x)
                 LastInput prover p ∧ (fromInputs prover p []).join = none from (this pre).1
  intro us
  induction us with
  | nil => exact ⟨fun _ _ => trivial,rfl⟩
  | cons t us ih =>
    cases t with
    | send =>
      simp only [List.cons_append,blankRequest,drawCount_send,request]
      exact ⟨fun _ _ => ih.1,rfl⟩
    | draw n =>
      simp only [List.cons_append,blankRequest,drawCount_draw,List.replicate_succ,request]
      exact ⟨fun _ => ⟨ih.2,ih.1⟩,ih.2⟩

theorem incoming_request (ts : List Move) (ds : List Message) (q : Endpoint Party Message A) :
    incoming verifier prover (request ts ds) q = replies ts q ds := by
  rw [incoming,connect_swap_log]
  rfl

theorem requestBits_send (ts : List Move) (f : Endpoint Party Bool (Option Message))
    (fs : Frames) (ds : List Message) :
    requestBits (.send :: ts) (f :: fs) ds = (f >>= fun
      | none => .done none
      | some m => requestBits ts fs ds >>= fun ms => .done (ms.map (m :: ·))) := by
  rw [requestBits,request,readFrames]
  congr 1
  funext x
  cases x <;> rfl

theorem requestBits_draw (n : Nat) (ts : List Move) (fs : Frames) (d : Message) (ds : List Message) :
    requestBits (.draw n :: ts) fs (d :: ds) =
      (sendAll prover d >>= fun _ => requestBits ts fs ds) := by
  rw [requestBits,request,readFrames]
  rfl

/-- Frame the replies with the verifier's own readers. -/
def bitStrategy {R C : Type} (phase : Phase R C) (limit : Nat) (p : Endpoint Party Bool A) :=
  strategy phase.turns (messagePeer verifier prover (fun _ f => f)
    (blankRequest phase.turns) (phase.frames limit) p)

/-- One message peer is fixed before any challenge. A failed stream
exchange gives too few replies for the parser to succeed. -/
theorem bitStrategy_exchange {R C : Type} (phase : Phase R C) (limit : Nat)
    (p : Endpoint Party Bool A) (c : C)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send])
    (back : phase.Backs False) (fit : phase.Fits c) :
    ((chainMessages phase.turns (phase.bitStrategy limit p) (phase.draws c)).mapM id).bind
      (fun xs => phase.reply.all (split phase.turns xs).1) =
        ((runAgainst verifier prover (requestBits phase.turns (phase.frames limit) (phase.draws c)) p).bind
          Prod.fst).bind phase.reply.all := by
  refine (phase.strategy_exchange (messagePeer verifier prover (fun _ f => f)
    (blankRequest phase.turns) (phase.frames limit) p) c back fit).trans ?_
  have h := messagePeer_replay verifier prover (fun _ f => f) verifier_ne_prover
    (blankRequest phase.turns) (phase.frames limit) p (sendCount phase.turns)
    (fun xs => request_total _ _ xs (List.length_replicate ..)) (blankRequest_last _ last) (phase.draws c)
  simp only [supply_blankRequest,incoming_request] at h
  unfold exchange requestBits
  rcases h with eq | ⟨eq,short⟩
  · rw [eq,Option.bind_some]
  rw [eq,Option.bind_none]
  unfold Replies.all
  split
  · next h => exact False.elim (Nat.not_le.mpr short (phase.takes _ _ _ h).1)
  · rfl

end Constructions.FlockTyped.Phase
