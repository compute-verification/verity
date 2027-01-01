module

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.PhaseDelivery

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

private theorem received_length (f : Message → Bool) (n : Nat) (xs m : Message)
    (p q : Endpoint Party Bool A)
    (ok : runAgainst verifier prover (receiveUntil f n xs) p = some (some m,q)) :
    xs.length ≤ m.length := by
  induction n generalizing xs p with
  | zero =>
    simp only [receiveUntil,runAgainst,Option.some.injEq,Prod.mk.injEq] at ok
    split at ok <;> simp_all
  | succ n ih =>
    rw [receiveUntil] at ok
    split at ok
    · simp only [runAgainst,Option.some.injEq,Prod.mk.injEq] at ok
      rw [ok.1]
    cases p <;> rw [runAgainst] at ok <;> try contradiction
    split at ok <;> try contradiction
    exact le_trans (by simp) (ih _ _ ok)

/-- Raising the limit never changes a completed reply or its continuation.
Conversely, a larger read is possible at the smaller limit precisely when
the actual reply fits. No parser law or peer honesty is needed. -/
theorem receiveUntil_budget (f : Message → Bool) (n k : Nat) (le : k ≤ n) (xs m : Message)
    (p q : Endpoint Party Bool A) :
    runAgainst verifier prover (receiveUntil f k xs) p = some (some m,q) ↔
      runAgainst verifier prover (receiveUntil f n xs) p = some (some m,q) ∧
        m.length ≤ xs.length + k := by
  induction n generalizing xs k p with
  | zero =>
    obtain rfl : k = 0 := by omega
    simp only [receiveUntil,runAgainst,Option.some.injEq,Prod.mk.injEq]
    split <;> simp; grind
  | succ n ih =>
    cases k with
    | zero =>
      rw [receiveUntil,receiveUntil]
      by_cases hx : f xs
      · simp [hx,runAgainst]; grind
      simp only [hx,Bool.false_eq_true,ite_false,runAgainst,Option.some.injEq,Prod.mk.injEq,
        reduceCtorEq,false_and,Nat.add_zero,false_iff]
      rintro ⟨ok,short⟩
      cases p <;> rw [runAgainst] at ok <;> try contradiction
      split at ok <;> try contradiction
      have long := received_length _ _ _ _ _ _ ok
      simp at long
      omega
    | succ k =>
      rw [receiveUntil,receiveUntil]
      split
      · simp [runAgainst]; grind
      cases p <;> simp only [runAgainst] <;> try simp
      rw [ih k (by omega)]
      simp [and_assoc]; intros; omega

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
        simp only [receiveFrame,receiveUntil_budget _ n k le,List.length_nil,Nat.zero_add]
        constructor
        · rintro ⟨m,q,r,⟨ok,fit⟩,⟨more,fits⟩,rfl⟩
          exact ⟨⟨m,q,r,ok,more,rfl⟩,List.forall_mem_cons.mpr ⟨fit,fits⟩⟩
        · rintro ⟨⟨m,q,r,ok,more,rfl⟩,fits⟩
          exact ⟨m,q,r,⟨ok,(List.forall_mem_cons.mp fits).1⟩,
            ⟨more,(List.forall_mem_cons.mp fits).2⟩,rfl⟩

/-- Exact reads are final under extension. Hence a longer exact frame
can never be mistaken for a shorter one. -/
private theorem incomplete {f : Message → Option Message}
    (stable : ∀ m, f m = some [] → Closed f m) (xs : Message) (b : Bool) (bs : Message)
    (ok : f (xs ++ b :: bs) = some []) : f xs ≠ some [] := by
  intro early
  have h := stable xs early (b :: bs)
  rw [ok] at h
  cases Option.some.inj h

theorem receiveFrame_sendAll {f : Message → Option Message}
    (stable : ∀ m, f m = some [] → Closed f m) (xs bs : Message) (limit : Nat)
    (ok : f (xs ++ bs) = some []) (fits : bs.length ≤ limit)
    (q : Endpoint Party Bool A) :
    runAgainst verifier prover (receiveFrame f limit xs)
      (sendAll verifier bs >>= fun _ => q) = some (some (xs ++ bs),q) := by
  induction bs generalizing xs limit with
  | nil =>
    rw [List.append_nil] at ok ⊢
    cases limit <;> simp only [receiveFrame, receiveUntil, ok, decide_true, ite_true] <;> rfl
  | cons b bs ih =>
    cases limit with
    | zero => simp at fits
    | succ limit =>
      have missing := incomplete stable xs b bs ok
      rw [receiveFrame, receiveUntil, ite_eq_right (by simpa only [decide_eq_true_eq] using missing), sendAll]
      change (if verifier ≠ prover ∧ verifier = verifier ∧ prover = prover then
        runAgainst verifier prover (receiveFrame f limit (xs ++ [b])) (sendAll verifier bs >>= fun _ => q)
        else none) = _
      rw [ite_eq_left ⟨verifier_ne_prover,rfl,rfl⟩,ih _ _ (by simpa using ok) (Nat.le_of_succ_le_succ fits)]
      simp

theorem sendAll_receiveFixed (bs : Message) (decode : Message → Option Message)
    (q : Option Message → Endpoint Party Bool A) :
    runAgainst verifier prover (sendAll prover bs)
      (receiveFixed verifier decode bs.length >>= q) = some ((),q (decode bs)) := by
  induction bs generalizing decode with
  | nil => rfl
  | cons b bs ih =>
    rw [List.length_cons,receiveFixed,sendAll]
    change (if verifier ≠ prover ∧ prover = prover ∧ verifier = verifier then
      runAgainst verifier prover (sendAll prover bs)
        (receiveFixed verifier (fun xs => decode (b :: xs)) bs.length >>= q) else none) = _
    rw [ite_eq_left ⟨verifier_ne_prover,rfl,rfl⟩,ih]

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
            rw [List.map_cons,bitReplies_draw,sendFrames,sendAll_receiveFixed]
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
