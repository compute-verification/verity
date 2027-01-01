module

public import constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.Channel

@[expose] public section
set_option autoImplicit false

namespace Verity.Endpoint
variable {L V A B C : Type} [DecidableEq L]

theorem runAgainst_bind (a b : L) (q : Endpoint L V B) (f : B → Endpoint L V C)
    (p : Endpoint L V A) :
    runAgainst a b (q >>= f) p =
      (runAgainst a b q p).bind fun x => runAgainst a b (f x.1) x.2 := by
  change runAgainst a b (Endpoint.bind q f) p = _
  induction q generalizing p with
  | done => rfl
  | send l x q ih =>
    cases p <;> simp only [Endpoint.bind, runAgainst, Option.bind_none]
    split <;> simp [ih]
  | recv l g ih =>
    cases p <;> simp only [Endpoint.bind, runAgainst, Option.bind_none]
    split <;> simp [ih]

/-- Core's two-sided completion additionally requires that the peer has returned. -/
theorem connect_result (a b : L) (q : Endpoint L V B) (p : Endpoint L V A) :
    (connect a b q p).2 = (runAgainst a b q p).bind fun
      | (x,.done y) => some (x,y)
      | _ => none := by
  induction q generalizing p with
  | done => cases p <;> rfl
  | send l x q ih =>
    cases p <;> simp only [connect, runAgainst, and_true, Option.bind_none]
    split <;> simp [ih]
  | recv l g ih =>
    cases p <;> simp only [connect, runAgainst, and_true, Option.bind_none]
    split <;> simp [ih]

end Verity.Endpoint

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

end Constructions.FlockTyped.Phase
