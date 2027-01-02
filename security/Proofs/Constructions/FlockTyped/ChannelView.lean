module

public import Proofs.Constructions.FlockTyped.Channel

/-! The complete delivery log, including the prefix before a refusal.
The schedule fixes the direction of each message. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Rounds Common

/-- Pair the messages that arrived with their senders. A missing reply
ends the log, even if more challenges were available. -/
def transcript (ts : List Move) (ms ds : List Message) : List (Party × Message) :=
  (ts.map fun t => if t.isDraw then verifier else prover).zip (weave ts ms ds)

/-- Reading the prover side of a transcript commutes with cutting off
the replies. In particular, the last challenge can go unanswered. -/
theorem sent_transcript (ts : List Move) (ms ds : List Message)
    (enough : drawCount ts ≤ ds.length) :
    Endpoint.sentValues prover (transcript ts ms ds) = ms.take (sendCount ts) := by
  induction ts generalizing ms ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [drawCount_send] at enough
      cases ms with
      | nil => rw [List.take_nil]; rfl
      | cons m ms =>
        rw [sendCount_send,List.take_succ_cons]
        exact congrArg (List.cons m) (ih ms ds enough)
    | draw w =>
      rw [drawCount_draw] at enough
      cases ds with
      | nil => simp at enough
      | cons d ds =>
        rw [sendCount_draw]
        exact ih ms ds (by simpa using enough)

/-- Each challenge and reply occupies one message slot, even an empty
message. Core delivers the actual challenges. The next reply need
only agree through the first refusal. -/
theorem answerTo_transcript (f : Nat → Message → Option Message)
    (ts : List Move) (k : Nat) (xs ms ds : List Message) (n : Nat)
    (hm : sendCount ts ≤ ms.length) (hd : drawCount ts ≤ ds.length)
    (answer : ∀ i < sendCount ts, i ≤ n →
      f (k+i) (xs ++ ds.take (drawsBeforeSend ts i)).flatten = (ms.take n)[i]?) :
    (Endpoint.connect prover verifier (Endpoint.answerTo verifier
      (fun i cs => (f i cs.flatten).map (fun m => [m]))
      (blankRequest ts [([] : Message)]) k xs) (request ts ds)).1 =
      transcript ts (ms.take n) ds := by
  induction ts generalizing k xs ms ds n with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [sendCount_send] at hm answer
      rw [drawCount_send] at hd
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        have first := answer 0 (Nat.zero_lt_succ _) (Nat.zero_le _)
        simp only [Nat.add_zero,drawsBeforeSend,List.take_zero,List.append_nil] at first
        rw [blankRequest,drawCount_send,request,Endpoint.answerTo,first]
        cases n with
        | zero => rfl
        | succ n =>
          have next := ih (k+1) xs ms ds n (by simpa using hm) hd (by
            intro i lt le
            have h := answer (i+1) (Nat.succ_lt_succ lt) (Nat.succ_le_succ le)
            rw [show k + (i+1) = k+1+i by omega] at h
            simpa only [drawsBeforeSend,List.take_succ_cons,List.getElem?_cons_succ] using h)
          exact congrArg (List.cons (prover,m)) next
    | draw w =>
      rw [sendCount_draw] at hm answer
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        have next := ih k (xs ++ [d]) ms ds n hm (by simpa using hd) (by
          intro i lt le
          have h := answer i lt le
          rw [drawsBeforeSend,Nat.add_comm 1,List.take_succ_cons] at h
          simpa only [List.append_assoc,List.singleton_append] using h)
        rw [blankRequest,drawCount_draw,List.replicate_succ,request]
        exact congrArg (List.cons (verifier,d)) next

/-- Running just the first n turns with their scheduled challenges gives
exactly the deliveries obtained by cutting the full log at n. The peer
may refuse, address the wrong party, or exhaust its input at any turn. -/
theorem connect_take {A : Type} (p : Endpoint Party Message A) (ts : List Move)
    (n : Nat) (ds : List Message) :
    (Endpoint.connect prover verifier p (request ts ds)).1.take n =
      (Endpoint.connect prover verifier p
        (request (ts.take n) (ds.take (drawCount (ts.take n))))).1 := by
  induction ts generalizing p n ds with
  | nil => cases p <;> simp [request, Endpoint.connect]
  | cons t ts ih =>
    cases n with
    | zero => cases p <;> rfl
    | succ n =>
      rw [List.take_succ_cons]
      cases t with
      | send =>
        rw [drawCount_send]
        cases p with
        | done | recv => rfl
        | send l m p =>
          simp only [request, Endpoint.connect]
          split
          · exact congrArg (List.cons (prover,m)) (ih p n ds)
          · rfl
      | draw w =>
        rw [drawCount_draw]
        cases ds with
        | nil => cases p <;> rfl
        | cons d ds =>
          cases p with
          | done | send => rfl
          | recv l next =>
            simp only [List.take_succ_cons, request, Endpoint.connect]
            split
            · exact congrArg (List.cons (verifier,d)) (ih (next d) n ds)
            · rfl

/-- The first n deliveries depend only on challenges scheduled in those
turns. This holds for arbitrary peers, including refusals and wrong sends. -/
theorem take_deliveries {A : Type} (p : Endpoint Party Message A) (ts : List Move)
    (n : Nat) (ds es : List Message)
    (same : ds.take (drawCount (ts.take n)) = es.take (drawCount (ts.take n))) :
    (Endpoint.connect prover verifier p (request ts ds)).1.take n =
      (Endpoint.connect prover verifier p (request ts es)).1.take n := by
  rw [connect_take, connect_take, same]

end Constructions.FlockTyped.Phase
