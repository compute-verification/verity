module

public import constructions.FlockTyped.Channel
public import constructions.FlockTyped.Framing
public import security.Proofs.Endpoint.Framing
public import Proofs.Constructions.FlockTyped.Channel

@[expose] public section
set_option autoImplicit false

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

local notation "Frames" => List (Endpoint Party Bool (Option Message))

theorem request_sends (ts : List Move) (ds : List Message)
    (count : ds.length = drawCount ts) (answer : Nat → Message) :
    (request ts ds).sentStream answer = ds.flatten := by
  induction ts generalizing ds answer with
  | nil =>
    have h : ds = [] := List.length_eq_zero_iff.mp count
    subst ds
    rfl
  | cons t ts ih =>
    cases t with
    | send => rw [request,Endpoint.sentStream,ih ds count]
    | draw w =>
      rw [drawCount_draw] at count
      cases ds with
      | nil => simp at count
      | cons d ds =>
        rw [request,Endpoint.sentStream,ih ds (Nat.succ.inj count),List.flatten_cons]

/-- The challenges available after arbitrary replies, in order. Splitting
the request into bits loses no information, even if a draw is missing. -/
theorem request_challenges (ts : List Move) (ds xs : List Message)
    {p : Endpoint Party Message Bool} (same : p.fragment = (request ts ds).fragment) :
    (p.repliesTo xs).flatMap Prod.snd = (ds.take (drawsBeforeSend ts xs.length)).flatten := by
  rw [← Endpoint.repliesTo_fragment,same,Endpoint.repliesTo_fragment]
  clear same p
  induction ts generalizing ds xs with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      cases xs with
      | nil => rfl
      | cons x xs => exact ih ds xs
    | draw n =>
      cases ds with
      | nil => simp [request,Endpoint.repliesTo]
      | cons d ds =>
        rw [request,Endpoint.repliesTo,List.flatMap_cons,ih ds xs,drawsBeforeSend,
          Nat.add_comm 1,List.take_succ_cons,List.flatten_cons]

theorem request_length (ts : List Move) (ds xs : List Message)
    {p : Endpoint Party Message Bool} (same : p.fragment = (request ts ds).fragment)
    (widths : ds.map List.length = drawWidths ts) :
    ((p.repliesTo xs).flatMap Prod.snd).length =
      ((drawWidths ts).take (drawsBeforeSend ts xs.length)).sum := by
  rw [request_challenges ts ds xs same,List.length_flatten,List.map_take,widths]

theorem request_total (ts : List Move) (ds : List Message) (nd : ds.length = drawCount ts) :
    ReadsFrom prover (request ts ds) (sendCount ts) true := by
  induction ts generalizing ds with
  | nil => exact .done
  | cons t ts ih =>
    cases t with
    | draw n =>
      rw [drawCount_draw] at nd
      cases ds with
      | nil => simp at nd
      | cons d ds => exact .send (ih ds (Nat.succ.inj nd))
    | send => rw [sendCount_send]; exact .recv fun _ => ih ds nd

theorem supply_blankRequest (ts : List Move) (ds : List Message) :
    supply false (blankRequest ts ([] : Message)) ds = request ts ds := by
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
    LastInput prover (blankRequest ts ([] : Message) >>= fun x => .done (some x)) := by
  rcases last with rfl | ⟨pre,rfl⟩
  · trivial
  suffices ∀ us, let p := blankRequest (us ++ [.send]) ([] : Message) >>= fun x => .done (some x)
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

/-- Frame the replies with the verifier's own readers. -/
def bitStrategy {R C : Type} (phase : Phase R C) (fs : Frames) (p : Endpoint Party Bool A) :=
  strategy phase.turns (messagePeer verifier prover (fun _ f => f)
    (blankRequest phase.turns ([] : Message)) fs p)

/-- One message peer is fixed before any challenge. A failed stream
exchange gives too few replies for the parser to succeed. -/
theorem bitStrategy_exchange {R C : Type} (phase : Phase R C) (fs : Frames)
    (p : Endpoint Party Bool A) (c : C)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send])
    (back : phase.Backs False) (fit : phase.Fits c) :
    ((chainMessages phase.turns (phase.bitStrategy fs p) (phase.draws c)).mapM id).bind
      (fun xs => phase.reply.all (split phase.turns xs).1) =
        ((runAgainst verifier prover ((request phase.turns (phase.draws c)).readFrames (fun _ r => r) fs) p).bind
          Prod.fst).bind phase.reply.all := by
  refine (phase.strategy_exchange (messagePeer verifier prover (fun _ f => f)
    (blankRequest phase.turns ([] : Message)) fs p) c back fit).trans ?_
  have h := messagePeer_replay verifier prover (fun _ f => f) verifier_ne_prover
    (blankRequest phase.turns ([] : Message)) fs p (sendCount phase.turns)
    (request_total _ _ (List.length_replicate ..)) (blankRequest_last _ last) (phase.draws c)
  simp only [supply_blankRequest,incoming_request] at h
  unfold exchange
  rcases h with eq | ⟨eq,short⟩
  · rw [eq,Option.bind_some]
  rw [eq,Option.bind_none]
  unfold Replies.all
  split
  · next h => exact False.elim (Nat.not_le.mpr short (phase.takes _ _ _ h).1)
  · rfl

end Constructions.FlockTyped.Phase
