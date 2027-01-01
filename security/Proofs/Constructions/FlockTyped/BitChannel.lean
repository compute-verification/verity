module

public import constructions.FlockTyped.BitChannel
public import security.Proofs.Rendezvous
public import Proofs.Constructions.FlockTyped.Channel

@[expose] public section
set_option autoImplicit false

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

local notation "Frames" => List (Endpoint Party Bool (Option Message))

/-- One whole-message prover for every challenge stream. Its state is
the actual residual bit endpoint. No future challenge enters this definition. -/
def messagePeer : List Move → Frames → Endpoint Party Bool A → Endpoint Party Message Unit
  | [], _, _ => .done ()
  | .send :: ts, f :: fs, p =>
    match runAgainst verifier prover f p with
    | some (some m,q) => .send verifier m (messagePeer ts fs q)
    | _ => .done ()
  | .draw _ :: ts, fs, p => .recv verifier fun d =>
    match runAgainst verifier prover (sendAll prover d) p with
    | some (_,q) => messagePeer ts fs q
    | none => .done ()
  | _, _, _ => .done ()

private theorem replies_done (ts : List Move) (ds : List Message) :
    replies ts (.done ()) ds = [] := by
  unfold replies
  cases request ts ds <;> rfl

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
  unfold bitReplies
  rw [requestBits_send, runAgainst_bind]
  cases runAgainst verifier prover f p with
  | none => rfl
  | some x =>
    obtain ⟨_|m,q⟩ := x
    · rfl
    simp only [Option.bind_some, runAgainst_bind]
    cases runAgainst verifier prover (requestBits ts fs ds) q with
    | none => rfl
    | some x => obtain ⟨_|ms,q⟩ := x <;> rfl

theorem bitReplies_draw (n : Nat) (ts : List Move) (fs : Frames)
    (p : Endpoint Party Bool A) (d : Message) (ds : List Message) :
    bitReplies (.draw n :: ts) fs p (d :: ds) =
      (runAgainst verifier prover (sendAll prover d) p).bind fun x => bitReplies ts fs x.2 ds := by
  unfold bitReplies
  rw [requestBits_draw, runAgainst_bind, Option.bind_assoc]

theorem last_tail {t : Move} {ts : List Move}
    (last : t :: ts = [] ∨ ∃ pre, t :: ts = pre ++ [.send]) :
    ts = [] ∨ ∃ pre, ts = pre ++ [.send] := by
  obtain ⟨pre,h⟩ := last.resolve_left (List.cons_ne_nil _ _)
  cases pre with
  | nil => exact .inl (List.cons.inj h).2
  | cons x xs => exact .inr ⟨xs,(List.cons.inj h).2⟩

theorem draw_before_send {n : Nat} {ts : List Move}
    (last : Move.draw n :: ts = [] ∨ ∃ pre, Move.draw n :: ts = pre ++ [.send]) :
    0 < sendCount ts := by
  obtain ⟨pre,h⟩ := last.resolve_left (List.cons_ne_nil _ _)
  rw [← sendCount_draw n, h, sendCount_append, sendCount_send]
  omega

/-- If the last turn is a reply, every failed rendezvous leaves a reply
missing. This includes a challenge the peer refuses to receive. -/
theorem bitReplies_spec (ts : List Move) (fs : Frames) (p : Endpoint Party Bool A)
    (ds : List Message) (last : ts = [] ∨ ∃ pre, ts = pre ++ [.send]) :
    let ms := replies ts (messagePeer ts fs p) ds
    bitReplies ts fs p ds = some ms ∨ (bitReplies ts fs p ds = none ∧ ms.length < sendCount ts) := by
  induction ts generalizing fs p ds with
  | nil => exact .inl rfl
  | cons t ts ih =>
    have tail := last_tail last
    cases t with
    | send =>
      cases fs with
      | nil =>
        right
        exact ⟨rfl, by simp [messagePeer,replies_done,sendCount_send]⟩
      | cons f fs =>
        simp only [bitReplies_send, messagePeer, send_replies, sendCount_send]
        cases runAgainst verifier prover f p with
        | none => simp
        | some x =>
          obtain ⟨_|m,q⟩ := x
          · simp
          rcases ih fs q ds tail with eq | ⟨eq,short⟩
          · simp [eq]
          · simp [eq,short]
    | draw n =>
      have pos := draw_before_send last
      cases ds with
      | nil =>
        right
        exact ⟨rfl, by rw [no_challenge,sendCount_draw]; exact pos⟩
      | cons d ds =>
        simp only [bitReplies_draw, messagePeer, draw_replies, ite_true, sendCount_draw]
        cases runAgainst verifier prover (sendAll prover d) p with
        | none => simp [replies_done,pos]
        | some x => exact ih fs x.2 ds tail

/-- Parsing the actual bit exchange agrees with parsing the replies of
one message endpoint, even when the bit peer stalls or sends malformed data. -/
theorem bitReplies_parse {R : Type} (ts : List Move) (fs : Frames) (p : Endpoint Party Bool A)
    (ds : List Message) (last : ts = [] ∨ ∃ pre, ts = pre ++ [.send])
    (reader : Replies R) (takes : Takes reader (sendCount ts)) :
    (bitReplies ts fs p ds).bind reader.all = reader.all (replies ts (messagePeer ts fs p) ds) := by
  rcases bitReplies_spec ts fs p ds last with eq | ⟨eq,short⟩
  · rw [eq,Option.bind_some]
  rw [eq,Option.bind_none]
  unfold Replies.all
  split
  · next h => exact False.elim (Nat.not_le.mpr short (takes _ _ _ h).1)
  · rfl

theorem exchangeBits_eq {R C : Type} (phase : Phase R C) (limit : Nat)
    (p : Endpoint Party Bool A) (c : C)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send]) :
    phase.exchangeBits limit p c =
      phase.exchange (messagePeer phase.turns (phase.frames limit) p) c :=
  bitReplies_parse _ _ _ _ last _ phase.takes

/-- One message prover represents the bit peer across every challenge and rerun.
Frame the replies with the verifier's own readers. -/
def bitStrategy {R C : Type} (phase : Phase R C) (limit : Nat) (p : Endpoint Party Bool A) :=
  strategy phase.turns (messagePeer phase.turns (phase.frames limit) p)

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
