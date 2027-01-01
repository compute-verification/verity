module
public import security.Proofs.Transmission

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.PhaseDelivery

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

private theorem bitReplies_cons_iff (ts : List Move) (r : Endpoint Party Bool (Option Message))
    (fs : List (Endpoint Party Bool (Option Message))) (p : Endpoint Party Bool A)
    (ds ms : List Message) :
    bitReplies (.send :: ts) (r :: fs) p ds = some ms ↔
      ∃ m q rest, runAgainst verifier prover r p = some (some m,q) ∧
        bitReplies ts fs q ds = some rest ∧ ms = m :: rest := by
  rw [bitReplies_send]
  cases runAgainst verifier prover r p with
  | none => simp
  | some x =>
    obtain ⟨_|m,q⟩ := x
    · simp
    simp [eq_comm]

theorem bitReplies_budget (ts : List Move) (fs : List (Message → Option Message))
    (k n : Nat) (le : k ≤ n) (p : Endpoint Party Bool A) (ds ms : List Message) :
    bitReplies ts (fs.map fun f => receiveFrame f k []) p ds = some ms ↔
      bitReplies ts (fs.map fun f => receiveFrame f n []) p ds = some ms ∧
        ∀ m ∈ ms, m.length ≤ k := by
  induction ts generalizing p ds fs ms with
  | nil =>
    change some [] = some ms ↔ some [] = some ms ∧ _
    simp; grind
  | cons t ts ih =>
    cases t with
    | draw l =>
      cases ds with
      | nil => change none = some ms ↔ none = some ms ∧ _; simp
      | cons d ds =>
        rw [bitReplies_draw,bitReplies_draw]
        cases runAgainst verifier prover (sendAll prover d) p with
        | none => simp
        | some x => exact ih fs _ ds ms
    | send =>
      cases fs with
      | nil => change none = some ms ↔ none = some ms ∧ _; simp
      | cons f fs =>
        rw [List.map_cons,List.map_cons,bitReplies_cons_iff,bitReplies_cons_iff]
        simp only [ih]
        simp only [receiveFrame,receiveUntil_budget prover verifier _ n k le,List.length_nil,Nat.zero_add]
        constructor
        · rintro ⟨m,q,r,⟨ok,fit⟩,⟨more,fits⟩,rfl⟩
          exact ⟨⟨m,q,r,ok,more,rfl⟩,List.forall_mem_cons.mpr ⟨fit,fits⟩⟩
        · rintro ⟨⟨m,q,r,ok,more,rfl⟩,fits⟩
          exact ⟨m,q,r,⟨ok,(List.forall_mem_cons.mp fits).1⟩,
            ⟨more,(List.forall_mem_cons.mp fits).2⟩,rfl⟩

theorem receiveFrame_sendAll {f : Message → Option Message}
    (stable : ∀ m, f m = some [] → Closed f m) (xs bs : Message) (limit : Nat)
    (ok : f (xs ++ bs) = some []) (fits : bs.length ≤ limit)
    (q : Endpoint Party Bool A) :
    runAgainst verifier prover (receiveFrame f limit xs)
      (sendAll verifier bs >>= fun _ => q) = some (some (xs ++ bs),q) := by
  apply (receiveUntil_from_iff _ _ _ _ _ _).mpr
  refine ⟨bs,rfl,rfl,Or.inr verifier_ne_prover,fits,?_⟩
  intro i le
  rw [decide_eq_true_eq]
  constructor
  · intro early
    have h := stable _ early (bs.drop i)
    rw [List.append_assoc,List.take_append_drop,ok] at h
    exact Nat.le_antisymm le (List.drop_eq_nil_iff.mp (Option.some.inj h).symm)
  · rintro rfl
    simpa using ok

/-- Streaming each complete response and buffering the challenge bits
recovers exactly the original list, even at adjacent sends. -/
theorem bitReplies_exact (ts : List Move) (p : Endpoint Party Message A)
    (ds : List Message) (fs : List (Message → Option Message)) (limit : Nat)
    (last : ts = [] ∨ ∃ pre, ts = pre ++ [.send])
    (full : (replies ts p ds).length = sendCount ts)
    (ok : List.Forall₂ (fun f m => f m = some []) fs (replies ts p ds))
    (stable : ∀ f ∈ fs, ∀ m, f m = some [] → Closed f m)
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
          rw [List.map_cons,bitReplies_send,sendFrames,
            receiveFrame_sendAll (stable f (by simp)) [] m limit (by simpa using first) fits.1]
          have next := ih q ds fs tail full more (fun g hg => stable g (by simp [hg])) fits.2
          simp only [List.nil_append,next,Option.map_some]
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
            exact ih (k d) ds fs tail full ok stable fits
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
  exact bitReplies_exact _ _ _ _ _ last (ok.length_eq.symm.trans phase.length_readers) ok stable.closed fits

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
