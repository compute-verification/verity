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

theorem bitReplies_send (ts : List Move) (f : Endpoint Party Bool (Option Message))
    (fs : Frames) (p : Endpoint Party Bool A) (ds : List Message) :
    bitReplies (.send :: ts) (f :: fs) p ds =
      match runAgainst verifier prover f p with
      | some (some m,q) => (bitReplies ts fs q ds).map (m :: ·)
      | _ => none := by
  rw [bitReplies,requestBits,request,runAgainst_readFrames_recv]
  cases runAgainst verifier prover f p with
  | none => rfl
  | some pair => obtain ⟨_|m,r⟩ := pair <;> rfl

theorem bitReplies_draw (n : Nat) (ts : List Move) (fs : Frames)
    (p : Endpoint Party Bool A) (d : Message) (ds : List Message) :
    bitReplies (.draw n :: ts) fs p (d :: ds) =
      (runAgainst verifier prover (sendAll prover d) p).bind fun x => bitReplies ts fs x.2 ds := by
  unfold bitReplies
  rw [requestBits_draw, runAgainst_bind, Option.bind_assoc]

/-- One message peer is fixed before any challenge. A failed stream
exchange gives too few replies for the parser to succeed. -/
theorem exchangeBits_eq {R C : Type} (phase : Phase R C) (limit : Nat)
    (p : Endpoint Party Bool A) (c : C)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send]) :
    phase.exchangeBits limit p c =
      phase.exchange (messagePeer verifier prover (fun _ f => f)
        (blankRequest phase.turns) (phase.frames limit) p) c := by
  have h := messagePeer_replay verifier prover (fun _ f => f) verifier_ne_prover
    (blankRequest phase.turns) (phase.frames limit) p (sendCount phase.turns)
    (fun xs => request_total _ _ xs (List.length_replicate ..)) (blankRequest_last _ last) (phase.draws c)
  simp only [supply_blankRequest,incoming_request] at h
  unfold exchangeBits exchange bitReplies requestBits
  rcases h with eq | ⟨eq,short⟩
  · rw [eq,Option.bind_some]
  rw [eq,Option.bind_none]
  unfold Replies.all
  split
  · next h => exact False.elim (Nat.not_le.mpr short (phase.takes _ _ _ h).1)
  · rfl

/-- Frame the replies with the verifier's own readers. -/
def bitStrategy {R C : Type} (phase : Phase R C) (limit : Nat) (p : Endpoint Party Bool A) :=
  strategy phase.turns (messagePeer verifier prover (fun _ f => f)
    (blankRequest phase.turns) (phase.frames limit) p)

theorem bitStrategy_exchange {R C : Type} (phase : Phase R C) (limit : Nat)
    (p : Endpoint Party Bool A) (c : C)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send])
    (back : phase.Backs False) (fit : phase.Fits c) :
    ((chainMessages phase.turns (phase.bitStrategy limit p) (phase.draws c)).mapM id).bind
      (fun xs => phase.reply.all (split phase.turns xs).1) = phase.exchangeBits limit p c :=
  (phase.strategy_exchange _ c back fit).trans (phase.exchangeBits_eq limit p c last).symm

/-- Answering a fixed request requires only the challenges received so far.
Old replies and the public input can be discarded by this class of provers. -/
theorem answerTo_request (reply : Nat → Message → Option Message)
    (all ts : List Move) (ds xs : List Message) (bs : Message) (i : Nat)
    (widths : ds.map List.length = drawWidths ts)
    (past : ∀ ys, (split all (xs ++ ys)).2.flatten = bs ++ (split ts ys).2.flatten) :
    answerTo verifier reply (request ts ds) i bs =
      sendFrames (serve (fun j ms => reply j (split all ms.tail).2.flatten)
        ts i ([] :: xs)) (drawWidths ts) := by
  induction ts generalizing ds xs bs i with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      have now : (split all xs).2.flatten = bs := by simpa [split] using past []
      simp only [request,answerTo,serve,List.tail_cons,now,drawWidths]
      cases reply i bs with
      | none => rfl
      | some m =>
        simp only [sendFrames,List.cons_append]
        refine congrArg (fun q => sendAll verifier m >>= fun _ => q) (ih ds (xs ++ [m]) bs (i+1) widths ?_)
        intro ys
        simpa only [List.append_assoc,List.singleton_append,split] using past (m :: ys)
    | draw n =>
      cases ds with
      | nil => contradiction
      | cons d ds =>
        simp only [List.map_cons,drawWidths,List.cons.injEq] at widths
        simp only [request,answerTo,serve,drawWidths,sendFrames,widths.1,List.cons_append]
        congr 1
        funext x
        cases x with
        | none => rfl
        | some m =>
          refine ih ds (xs ++ [m]) (bs ++ m) i widths.2 ?_
          intro ys
          simpa only [List.append_assoc,List.singleton_append,split,List.flatten_cons] using past (m :: ys)

end Constructions.FlockTyped.Phase
