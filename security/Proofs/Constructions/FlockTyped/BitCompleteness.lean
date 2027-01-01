module
public import security.Proofs.Transmission

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.PhaseDelivery

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

/-- Streaming each complete response and buffering the challenge bits
recovers exactly the original list, even at adjacent sends. Only
prefixes of the actual replies matter. Other inputs are unrestricted. -/
theorem bitReplies_exact (ts : List Move) (p : Endpoint Party Message A)
    (ds : List Message) (fs : List (Message → Option Message)) (limit : Nat)
    (last : ts = [] ∨ ∃ pre, ts = pre ++ [.send])
    (full : (replies ts p ds).length = sendCount ts)
    (ok : List.Forall₂ (fun f m => ∀ i, i ≤ m.length →
      (f (m.take i) = some [] ↔ i = m.length)) fs (replies ts p ds))
    (fits : ∀ m ∈ replies ts p ds, m.length ≤ limit) :
    bitReplies ts (fs.map fun f => receiveFrame f limit [])
      (sendFrames p (ds.map List.length)) ds = some (replies ts p ds) := by
  induction ts generalizing p ds fs with
  | nil =>
    cases p <;> rfl
  | cons t ts ih =>
    have tail := last_tail last
    cases t with
    | send =>
      rw [sendCount_send] at full
      rw [send_replies] at full ok fits ⊢
      cases p with
      | done | recv => simp at full
      | send l m q =>
        by_cases h : l = verifier
        · subst l
          simp only [ite_true,List.length_cons,Nat.succ.injEq,List.forall_mem_cons] at full ok fits ⊢
          obtain ⟨f,fs,first,more,rfl⟩ := List.forall₂_cons_right_iff.mp ok
          have read (r : Endpoint Party Bool (Option A)) :
              runAgainst verifier prover (receiveFrame f limit [])
                (sendAll verifier m >>= fun _ => r) = some (some m,r) := by
            refine (receiveUntil_iff verifier_ne_prover _ _ _ _ _).mpr ⟨rfl,fits.1,?_⟩
            simpa only [decide_eq_true_eq] using first
          rw [List.map_cons,bitReplies_send,sendFrames,read]
          simp only [ih q ds fs tail full more fits.2,Option.map_some]
        · simp [h] at full
    | draw n =>
      have pos := draw_before_send last
      rw [sendCount_draw] at full
      cases ds with
      | nil => rw [no_challenge] at full; simp at full; omega
      | cons d ds =>
        rw [draw_replies] at full ok fits ⊢
        cases p with
        | done | send => simp at full; omega
        | recv l k =>
          by_cases h : l = verifier
          · subst l
            simp only [ite_true] at full ok fits ⊢
            rw [List.map_cons,bitReplies_draw,sendFrames,sendAll_receiveFixed verifier_ne_prover]
            exact ih (k d) ds fs tail full ok fits
          · simp [h] at full; omega

/-- All challenge widths are public and fixed independently of their values. -/
theorem bitReplies_encoded {R C : Type} (phase : Phase R C) (limit : Nat)
    (p : Endpoint Party Message A) (c : C)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send])
    (stable : phase.Stable) (back : phase.Backs False) (fit : phase.Fits c)
    (ok : List.Forall₂ (fun f m => f m = some []) phase.readers (replies phase.turns p (phase.draws c)))
    (fits : ∀ m ∈ replies phase.turns p (phase.draws c), m.length ≤ limit) :
    bitReplies phase.turns (phase.frames limit) (sendFrames p (drawWidths phase.turns)) (phase.draws c) =
      some (replies phase.turns p (phase.draws c)) := by
  unfold frames
  rw [← phase.widths back c fit]
  refine bitReplies_exact _ _ _ _ _ last (ok.length_eq.symm.trans phase.length_readers) ?_ fits
  refine List.forall₂_of_length_eq_of_get ok.length_eq ?_
  intro j hj hj' i le
  have complete := ok.get hj hj'
  constructor
  · intro early
    have h := stable.closed _ (List.get_mem _ ⟨j,hj⟩) _ early
      (((replies phase.turns p (phase.draws c)).get ⟨j,hj'⟩).drop i)
    rw [List.take_append_drop,complete] at h
    exact Nat.le_antisymm le (List.drop_eq_nil_iff.mp (Option.some.inj h).symm)
  · rintro rfl
    simpa using complete

theorem exchangeBits_exact {R C : Type} (phase : Phase R C) (limit : Nat)
    (p : Endpoint Party Message A) (c : C)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send])
    (stable : phase.Stable) (back : phase.Backs False) (fit : phase.Fits c)
    (ok : List.Forall₂ (fun f m => f m = some []) phase.readers (replies phase.turns p (phase.draws c)))
    (fits : ∀ m ∈ replies phase.turns p (phase.draws c), m.length ≤ limit) :
    phase.exchangeBits limit (sendFrames p (drawWidths phase.turns)) c = phase.exchange p c := by
  rw [exchangeBits,phase.bitReplies_encoded limit p c last stable back fit ok fits]
  rfl

open Rounds.Execution

/-- The same response is recovered from the encoded peer as from its
turn function. All framing conditions refer to the typed response. -/
theorem bitReplies_peer {R C : Type} (phase : Phase R C) (limit : Nat)
    (f : Nat → List Message → Option Message) (c : C) (r : R)
    (last : phase.turns = [] ∨ ∃ pre, phase.turns = pre ++ [.send])
    (stable : phase.Stable) (b : phase.Backs False) (back : phase.Backs True)
    (fit : phase.Fits c) (shaped : phase.Shaped r)
    {xs : List Message}
    (run : chainMessages phase.turns (Strategy.turns f) (phase.draws c) = xs.map some)
    (parts : split phase.turns xs = (phase.messages r,phase.draws c))
    (fits : ∀ m ∈ phase.messages r, m.length ≤ limit) :
    bitReplies phase.turns (phase.frames limit) (sendFrames (phase.peer f) (drawWidths phase.turns))
      (phase.draws c) = some (phase.messages r) := by
  have msgs := phase.peer_messages f c b fit run (by rw [parts]; exact phase.length_messages r shaped)
  rw [parts] at msgs
  have ok := (phase.readers_messages back r shaped).imp
    (S := fun g m => g m = some []) (fun _ _ h => by simpa using h [])
  rw [phase.bitReplies_encoded limit _ c last stable b fit (by rw [msgs]; exact ok)
    (by rw [msgs]; exact fits),msgs]

end Constructions.FlockTyped.Phase
