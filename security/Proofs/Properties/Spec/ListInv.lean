module

public import Proofs.Properties.Spec.ListFuel
public import Proofs.Properties.Spec.Loop

/-!
# A list's soundness from an entry's: the invariant

`reach` is where the verifier's walk stops among the rounds of the run itself: its first round the log has no message
for, or its last. A push never moves it back, and a message the verifier sends to no one there moves it on, so every
such message is before it (`Fresh`), and then the walk is never done: a bit it ends with is one of them at `reach`.

`Inv` is the invariant of the simulation (`invariant_inv`). Once entry `k`'s verifier has its bit, the list verifier
holds it on every later log (`walk_done_stable`, `Done`), so the list's game has an accepted run where `G` fails only
where the entry's has (`inv_after`). `listSoundFor` is the list's soundness from entry `k`'s.
-/

@[expose] public section

namespace Core.Spec.ListSim

open Verity Properties.Spec.Loop
open scoped ENNReal

section Front

/-- Where the verifier's walk over `O` from the place `n` stops among the rounds of the run itself: its first round
the log `M` has no message for, or its last. -/
def reach {W : Type} (parties : List Party) : Order W → Log → Nat → Nat
  | .round m next, M, n =>
    if !m.holds .verifier then reach parties (next none) M (n + 1)
    else match M.message n with
      | some e => reach parties (next (if m.read parties then some e.bytes else none)) (M.without n) (n + 1)
      | none => n
  | .run _ _ _ _ next, M, n => reach parties next (M.outside n) (n + 1)
  | .last _, _, n => n

variable (parties : List Party)

theorem reach_ge {W : Type} (O : Order W) : ∀ (M : Log) (n : Nat), n ≤ reach parties O M n := by
  induction O with
  | round m next ih =>
    intro M n
    simp only [reach]
    split
    · exact (Nat.le_succ n).trans (ih _ _ _)
    · split
      · exact (Nat.le_succ n).trans (ih _ _ _)
      · exact le_refl _
  | run rid input rparties inner next _ ihNext =>
    intro M n
    simp only [reach]
    exact (Nat.le_succ n).trans (ihNext _ _)
  | last check => intro M n; simp [reach]

/-- A push never moves `reach` back. -/
theorem reach_push {W : Type} (O : Order W) : ∀ (M : Log) (n : Nat) (e : Entry),
    reach parties O M n ≤ reach parties O (M.push e) n := by
  induction O with
  | round m next ih =>
    intro M n e
    simp only [reach]
    split
    · exact ih _ _ _ _
    · cases hM : M.message n with
      | some e0 =>
        rw [Log.message_push_of e (by simp [hM]), hM]
        simp only
        rw [Log.without_push_of e (by simp [hM])]
        exact ih _ _ _ _
      | none =>
        simp only
        split
        · exact (Nat.le_succ n).trans (reach_ge parties _ _ _)
        · exact le_refl _
  | run rid input rparties inner next _ ihNext =>
    intro M n e
    simp only [reach]
    by_cases hh : e.run.head? = some n
    · rw [Log.outside_push_self e hh]
    · rw [Log.outside_push_ne e hh]; exact ihNext _ _ _
  | last check => intro M n e; simp [reach]

/-- **A bit the walk ends with is a message the verifier sends to no one at `reach`.** -/
theorem walk_done_front (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (M : Log) (h : Held) (w : Option Waits) (bit : Option Stamped),
    O.walk .verifier d id parties () M h w = .done bit → ∃ e ∈ M, Own e ∧ e.place = reach parties O M h.size := by
  induction O with
  | round m next ih =>
    intro id M h w bit hw
    rw [walk_round] at hw
    simp only [reach]
    by_cases hh : (!m.holds .verifier) = true
    · rw [if_pos hh] at hw ⊢
      obtain ⟨e, he, ho, hp⟩ := ih none id M _ w bit hw
      exact ⟨e, he, ho, by simpa using hp⟩
    · rw [if_neg hh] at hw ⊢
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw
        split at hw
        · rename_i mv hs
          subst hw
          cases hmsg : M.message h.size with
          | none => rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
          | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; cases h1
        · rename_i r L' h' hs
          obtain ⟨e, hmsg, rfl, rfl, rfl⟩ := step_on hs
          rw [hmsg]
          obtain ⟨e', he', ho, hp⟩ := ih _ id _ _ none bit hw
          exact ⟨e', Log.mem_without he', ho, by simpa using hp⟩
      · cases hw
  | run rid input rparties inner next _ ihNext =>
    intro id M h w bit hw
    rw [walk_run] at hw
    simp only [reach]
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    split at hw
    · obtain ⟨e, he, ho, hp⟩ := ihNext id _ _ w bit hw
      exact ⟨e, Log.mem_outside he, ho, by simpa using hp⟩
    · obtain ⟨e, he, ho, hp⟩ := ihNext id _ _ _ bit hw
      exact ⟨e, Log.mem_outside he, ho, by simpa using hp⟩
    · rename_i hd _
      exact absurd (under_done hw) (hd _)
  | last check =>
    intro id M h w bit hw
    rw [walk_last] at hw
    simp only [reach]
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw
      · rename_i e hf
        have h1 := Array.mem_of_find?_eq_some hf
        have h2 := Array.find?_some hf
        simp only [Bool.and_eq_true, List.isEmpty_iff, beq_iff_eq] at h2
        exact ⟨e, h1, ⟨h2.1.1.1, h2.1.2, h2.2⟩, h2.1.1.2⟩
      · cases hw
    · cases hw

/-- **The verifier's message of the run itself is at `reach`**, and once the log has a message there, `reach` is past
it. -/
theorem walk_send_front (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (M : Log) (h : Held) (w : Option Waits) (f : Nat) (rs : List Party) (bytes : ByteArray)
      (s : String) (pg : Option String) (kp : Bool),
    O.walk .verifier d id parties () M h w = .send [] f rs bytes s pg kp →
    reach parties O M h.size = f ∧
      ∀ e : Entry, e.run = [] → e.place = f → reach parties O M h.size < reach parties O (M.push e) h.size := by
  induction O with
  | round m next ih =>
    intro id M h w f rs bytes s pg kp hw
    rw [walk_round] at hw
    simp only [reach]
    by_cases hh : (!m.holds .verifier) = true
    · rw [if_pos hh] at hw
      simp only [if_pos hh]
      obtain ⟨h1, h2⟩ := ih none id M _ w f rs bytes s pg kp hw
      simp only [Array.size_push] at h1 h2
      exact ⟨h1, h2⟩
    · rw [if_neg hh] at hw
      simp only [if_neg hh]
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw
        split at hw
        · rename_i mv hs
          subst hw
          cases hmsg : M.message h.size with
          | none =>
            rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
            refine ⟨rfl, fun e hr hp => ?_⟩
            have hat : Log.At h.size e = true := by simp [Log.At, hr, hp]
            rw [Log.message_push_none e hmsg hat]
            exact Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (reach_ge parties _ _ _)
          | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; cases h1
        · rename_i r L' h' hs
          obtain ⟨e0, hmsg, rfl, rfl, rfl⟩ := step_on hs
          obtain ⟨h1, h2⟩ := ih _ id _ _ none f rs bytes s pg kp hw
          simp only [Array.size_push] at h1 h2
          rw [hmsg]
          refine ⟨h1, fun e hr hp => ?_⟩
          rw [Log.message_push_of e (by simp [hmsg]), hmsg]
          simp only
          rw [Log.without_push_of e (by simp [hmsg])]
          exact h2 e hr hp
      · cases hw
  | run rid input rparties inner next _ ihNext =>
    intro id M h w f rs bytes s pg kp hw
    rw [walk_run] at hw
    simp only [reach]
    have hpush : ∀ e : Entry, e.run = [] → Log.outside (M.push e) h.size = (M.outside h.size).push e := fun e hr =>
      Log.outside_push_ne e (by simp [hr])
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    cases x with
    | done bit =>
      obtain ⟨h1, h2⟩ := ihNext id _ _ w f rs bytes s pg kp hw
      simp only [Array.size_push] at h1 h2
      exact ⟨h1, fun e hr hp => by rw [hpush e hr]; exact h2 e hr hp⟩
    | wait wake senders =>
      obtain ⟨h1, h2⟩ := ihNext id _ _ _ f rs bytes s pg kp hw
      simp only [Array.size_push] at h1 h2
      exact ⟨h1, fun e hr hp => by rw [hpush e hr]; exact h2 e hr hp⟩
    | _ => simp [Move.under] at hw
  | last check =>
    intro id M h w f rs bytes s pg kp hw
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw <;> cases hw
    · cases hw

/-- Every message the verifier sends to no one in the run itself is before `reach`. -/
def Fresh {W : Type} (O : Order W) (M : Log) : Prop := ∀ e ∈ M, Own e → e.place < reach parties O M 0

theorem fresh_empty {W : Type} (O : Order W) : Fresh parties O #[] := fun _ he => by simp at he

/-- **Where `Fresh` holds, the walk is never done.** -/
theorem fresh_not_done {W : Type} (O : Order W) (M : Log) (hF : Fresh parties O M) (d : Device) (id : String)
    (bit : Option Stamped) : O.walk .verifier d id parties () M #[] none ≠ .done bit := by
  intro hw
  obtain ⟨e, he, ho, hp⟩ := walk_done_front parties d O id M #[] none bit hw
  have := hF e he ho
  simp only [Array.size_empty] at hp
  omega

theorem fresh_push_other {W : Type} (O : Order W) (M : Log) (hF : Fresh parties O M) (e : Entry) (he : ¬ Own e) :
    Fresh parties O (M.push e) := by
  intro e' he' ho
  rcases Array.mem_push.mp he' with he' | rfl
  · exact Nat.lt_of_lt_of_le (hF e' he' ho) (reach_push parties O M 0 e)
  · exact absurd ho he

theorem fresh_push_own {W : Type} (O : Order W) (M : Log) (hF : Fresh parties O M) (d : Device) (id : String)
    (f : Nat) (rs : List Party) (bytes : ByteArray) (s : String) (pg : Option String) (kp : Bool)
    (hw : O.walk .verifier d id parties () M #[] none = .send [] f rs bytes s pg kp) (e : Entry) (hr : e.run = [])
    (hp : e.place = f) : Fresh parties O (M.push e) := by
  obtain ⟨h1, h2⟩ := walk_send_front parties d O id M #[] none f rs bytes s pg kp hw
  simp only [Array.size_empty] at h1 h2
  have hlt := h2 e hr hp
  intro e' he' ho
  rcases Array.mem_push.mp he' with he' | rfl
  · exact Nat.lt_trans (hF e' he' ho) hlt
  · rw [hp, ← h1]; exact hlt

end Front

section Steps

/-- **A step that goes on** is a wait, or pushes the entry of the move it makes (`Pushed`), its party's, at the run's
count. -/
theorem step_inr_log {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inr R) :
    (R.log = run.log ∧ R.waits = run.waits + 1) ∨
      ∃ (q : Party) (mv : Move) (e : Entry), pickOf first ms = some (q, mv) ∧ R.log = run.log.push e ∧ R.waits = run.waits ∧
        e.time = run.log.size + run.waits ∧ e.sender = q ∧ Pushed mv e := by
  unfold step at h
  split at h
  · rename_i p path place receivers bytes spec program kept hp
    split at h
    · cases h
      exact .inr ⟨p, _, _, hp, rfl, rfl, rfl, rfl, .inl ⟨_, _, _, _, _, rfl⟩⟩
    · cases h
  · rename_i path place result hp
    cases path with
    | nil => simp at h
    | cons j rest =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h
      subst h
      exact .inr ⟨.verifier, _, _, hp, rfl, rfl, rfl, rfl, .inr ⟨by simp, _, rfl⟩⟩
  · cases h
  · cases h
  · split at h
    · cases h; exact .inl ⟨rfl, rfl⟩
    · cases h

variable (device : Party → Nat → Device)

/-- An entry on party `p`'s clock, a message of the prover's reaching it as `arrival` says. -/
def stamp (arrival : Nat → Party → Nat) (p : Party) (e : Entry) : Entry :=
  { e with time := if e.sender == .prover && p != .prover then max (arrival e.time p) (device p e.time).now
                   else (device p e.time).now }

theorem holdsAt_eq (st : State) (p : Party) : holdsAt device st p = (st.run.log.of p).map (stamp device st.arrival p) :=
  rfl

/-- What a party holds after a step, where every entry before it is before the count: what it held, and the step's
entry where it is the entry's sender or a receiver. -/
theorem holdsAt_next (σ : State) (turn : Turn) (R : Run) (c : ByteArray) (p : Party)
    (ht : ∀ e ∈ σ.run.log, e.time < σ.run.log.size + σ.run.waits) :
    (R.log = σ.run.log → holdsAt device (nextOf device σ turn R c) p = holdsAt device σ p) ∧
    (∀ e, R.log = σ.run.log.push e → ∃ e' : Entry, e'.run = e.run ∧ e'.place = e.place ∧ e'.sender = e.sender ∧
      e'.receivers = e.receivers ∧ e'.bytes = e.bytes ∧
      ((e.sender == p || e.receivers.contains p) = false → holdsAt device (nextOf device σ turn R c) p = holdsAt device σ p) ∧
      ((e.sender == p || e.receivers.contains p) = true →
        holdsAt device (nextOf device σ turn R c) p = (holdsAt device σ p).push e')) := by
  have hmap : (σ.run.log.of p).map (stamp device (nextOf device σ turn R c).arrival p) =
      (σ.run.log.of p).map (stamp device σ.arrival p) := by
    refine Array.map_congr_left fun e he => ?_
    have hlt := ht e (Array.mem_filter.mp he).1
    simp [stamp, nextOf, Nat.ne_of_lt hlt]
  refine ⟨fun hR => ?_, fun e hR => ?_⟩
  · rw [holdsAt_eq, holdsAt_eq, show (nextOf device σ turn R c).run.log = σ.run.log from hR]
    exact hmap
  · rw [holdsAt_eq, holdsAt_eq, show (nextOf device σ turn R c).run.log = σ.run.log.push e from hR]
    simp only [Log.of, Array.filter_push]
    simp only [Log.of] at hmap
    refine ⟨stamp device (nextOf device σ turn R c).arrival p e, rfl, rfl, rfl, rfl, rfl, fun hf => ?_, fun ht => ?_⟩
    · rw [if_neg (by simpa using hf)]; exact hmap
    · rw [if_pos ht, Array.map_push, hmap]

/-- Where every entry is before the count, so it is after a step that goes on. -/
theorem times_next {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (ht : ∀ e ∈ run.log, e.time < run.log.size + run.waits)
    (h : step send first ms run = .inr R) : ∀ e ∈ R.log, e.time < R.log.size + R.waits := by
  rcases step_inr_log h with ⟨hlog, hw⟩ | ⟨q, mv, e, -, hlog, hw, he, -, -⟩
  · intro e' he'
    rw [hlog] at he' ⊢
    rw [hw]
    have := ht e' he'
    omega
  · intro e' he'
    rw [hlog] at he'
    rw [hlog, hw, Array.size_push]
    rcases Array.mem_push.mp he' with he' | rfl
    · have := ht e' he'
      omega
    · omega

end Steps

section Inv

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)

/-- **The invariant of the simulation**: the list's run has bit 0, every entry of either run is before its count, and
every message entry `k`'s verifier holds that it sends to no one in the run itself is before `reach`. -/
def Inv (device : Party → Nat → Device) (σL σS : State) : Prop :=
  σL.run.bit = false ∧ (∀ e ∈ σL.run.log, e.time < σL.run.log.size + σL.run.waits) ∧
    (∀ e ∈ σS.run.log, e.time < σS.run.log.size + σS.run.waits) ∧
    Fresh S.parties (S.order ppS xS) (holdsAt device σS .verifier)

theorem inv_empty : Inv S ppS xS device {} {} :=
  ⟨rfl, fun _ he => by simp at he, fun _ he => by simp at he, fun _ he => by simp [holdsAt, Log.of] at he⟩

/-- Where the invariant holds, entry `k`'s verifier is never done, on any randomness. -/
theorem inv_nd {σL σS : State} (hJ : Inv S ppS xS device σL σS) (r : Nat → Option ByteArray) (b : Option Stamped) :
    entryV device S ppS xS σS r ≠ .done b :=
  fresh_not_done S.parties (S.order ppS xS) _ hJ.2.2.2 _ S.id b

variable (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)

include hk hv h in
/-- Where the invariant holds, the list verifier never sends the bit of the list's run. -/
theorem inv_acc (hJ : Inv S ppS xS device σL σS) (r : Nat → Option ByteArray) (place : Nat)
    (result : Flock.V Unit) : listV specs pp x device σL r ≠ .output [] place result := by
  intro hout
  have LM := list_move specs pp x k device S ppS xS hk hv σL σS h.shared h.arrival h.count h.kept r noTurn noTurn
  simp only [moveAt] at LM
  cases hA : ahead (movesWith specs pp x k device σL r (entryV device S ppS xS σS r)) with
  | some m' =>
    have h1 := LM.1 m' hA
    unfold ahead at hA
    obtain ⟨⟨j, a⟩, -, rfl⟩ := Option.map_eq_some_iff.mp hA
    exact under_output_nil (h1.symm.trans hout)
  | none =>
    have hf : firstAt (movesWith specs pp x k device σL r (entryV device S ppS xS σS r)) = none := by
      unfold ahead at hA
      exact Option.map_eq_none_iff.mp hA
    have hp := (movesWith_none specs pp x k device σL r _).mp hf k (k_lt S ppS xS hk)
    simp only [ite_true] at hp
    have hw : ∃ w s, entryV device S ppS xS σS r = .wait w s := by
      have hnd := inv_nd S ppS xS hJ r
      generalize entryV device S ppS xS σS r = a at hp hnd ⊢
      rcases a with _ | _ | _ | _ | ⟨w, s⟩ | b <;> simp_all [passes]
    obtain ⟨w, s, hws⟩ := LM.2.1 hA hw
    simp only [listV] at hout
    rw [hws] at hout
    cases hout

/-- **The invariant goes on with the simulation.** -/
theorem inv_next (hJ : Inv S ppS xS device σL σS) (ρ : Nat → Option ByteArray) (c : ByteArray) (RS RL : Run)
    (hs : stepS specs pp x k device P S ppS xS σL σS ρ = .inr RS)
    (hl : stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c) = .inr RL) :
    Inv S ppS xS device (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) := by
  obtain ⟨hbit, htL, ht, hF⟩ := hJ
  refine ⟨(step_inr_bit hl).trans hbit, times_next htL hl, times_next ht hs, ?_⟩
  have HN := holdsAt_next device σS (turnOf (plan specs pp x k device P σL)) RS c .verifier ht
  rcases step_inr_log hs with ⟨hlog, -⟩ | ⟨q, mv, e, hp, hlog, -, -, hq, hpu⟩
  · rw [HN.1 hlog]; exact hF
  · obtain ⟨e', hr, hpl, hsd, hrc, -, hH0, hH1⟩ := HN.2 e hlog
    cases hb : (e.sender == Party.verifier || e.receivers.contains .verifier)
    · rw [hH0 hb]; exact hF
    · rw [hH1 hb]
      by_cases ho : Own e'
      · have hoe : Own e := ⟨hr ▸ ho.1, hsd ▸ ho.2.1, hrc ▸ ho.2.2⟩
        have hqv : q = .verifier := hq.symm.trans hoe.2.1
        subst hqv
        rcases hpu with ⟨rs, bytes, s, pg, kp, hmv⟩ | ⟨hne, -⟩
        · have hm := pickOf_mem hp
          simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
          rcases hm with ⟨-, hm⟩ | ⟨hq', -⟩
          · rw [hmv, hoe.1] at hm
            exact fresh_push_own S.parties (S.order ppS xS) _ hF _ S.id e.place rs bytes s pg kp hm.symm e'
              (hr.trans hoe.1) hpl
          · cases hq'
        · exact absurd hoe.1 hne
      · exact fresh_push_other S.parties (S.order ppS xS) _ hF e' ho

end Inv

section Stable

theorem walk_waits_not_done (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (ws : Waits) (bit : Option Stamped),
    O.walk .verifier d id parties () M h (some ws) ≠ .done bit := by
  induction O with
  | round m next ih =>
    intro id parties M h ws bit hw
    rw [walk_round] at hw
    split at hw
    · exact ih none id parties M _ ws bit hw
    · obtain ⟨wake, senders⟩ := ws
      simp at hw
  | run rid input rparties inner next _ ihNext =>
    intro id parties M h ws bit hw
    rw [walk_run] at hw
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    split at hw
    · exact ihNext id parties _ _ ws bit hw
    · exact ihNext id parties _ _ _ bit hw
    · rename_i hd _
      exact absurd (under_done hw) (hd _)
  | last check =>
    intro id parties M h ws bit hw
    rw [walk_last] at hw
    obtain ⟨wake, senders⟩ := ws
    simp at hw

theorem step_dev_some {W : Type} {m : Message W} {p : Party} {d d' : Device} {id : String} {parties : List Party}
    {g : p.Reads W} {M : Log} {h : Held} {e : Entry} (hM : M.message h.size = some e) :
    m.step p d' id parties g M h = m.step p d id parties g M h := by
  unfold Message.step
  simp only [hM]

/-- **A bit the walk ends with stays**, on any device and once the log has one more entry. -/
theorem walk_done_stable (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (bit : Option Stamped),
    O.walk .verifier d id parties () M h w = .done bit → ∀ d' : Device,
      O.walk .verifier d' id parties () M h w = .done bit ∧
        ∀ e, O.walk .verifier d' id parties () (M.push e) h w = .done bit := by
  induction O with
  | round m next ih =>
    intro id parties M h w bit hw d'
    rw [walk_round] at hw
    simp only [walk_round]
    by_cases hh : (!m.holds .verifier) = true
    · rw [if_pos hh] at hw
      simp only [if_pos hh]
      exact ih none id parties M _ w bit hw d'
    · rw [if_neg hh] at hw
      simp only [if_neg hh]
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        cases hmsg : M.message h.size with
        | none =>
          cases hst : m.step .verifier d id parties () M h with
          | move mv =>
            rw [hst] at hw
            simp only at hw
            subst hw
            rcases step_move_none hmsg hst with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
          | on r L' h' =>
            obtain ⟨_, h1, _⟩ := step_on hst
            rw [hmsg] at h1; cases h1
        | some e0 =>
          have hd : m.step .verifier d' id parties () M h = m.step .verifier d id parties () M h :=
            step_dev_some hmsg
          cases hst : m.step .verifier d id parties () M h with
          | move mv =>
            rw [hst] at hw
            simp only at hw
            subst hw
            obtain ⟨_, h1⟩ := step_move_some hmsg hst
            cases h1
          | on r L' h' =>
            rw [hst] at hw
            simp only at hw
            have IH := ih r id parties L' h' none bit hw d'
            obtain ⟨_, _, hL', _, _⟩ := step_on hst
            refine ⟨by rw [hd, hst]; exact IH.1, fun e => ?_⟩
            rw [step_congr_some (m := m) (p := .verifier) (d := d') (g := ()) hmsg
              ((Log.message_push_of e (by simp [hmsg])).trans hmsg), hd, hst]
            simp only
            rw [Log.without_push_of e (by simp [hmsg]), ← hL']
            exact IH.2 e
      · cases hw
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties M h w bit hw d'
    rw [walk_run] at hw
    simp only [walk_run]
    have hin : ∀ (L : Log) (b' : Option Stamped), innerOf d rid rparties inner L = .done b' →
        innerOf d' rid rparties inner L = .done b' ∧ ∀ e, innerOf d' rid rparties inner (L.push e) = .done b' := by
      intro L b' hL
      unfold innerOf at hL ⊢
      split
      · rename_i hc
        rw [if_pos hc] at hL
        exact ihInner rid rparties L #[] none b' hL d'
      · rename_i hc
        rw [if_neg hc] at hL
        exact ⟨hL, fun _ => hL⟩
    generalize hx : innerOf d rid rparties inner (M.inside h.size) = x at hw
    cases x with
    | done b' =>
      simp only at hw
      have I := hin _ b' hx
      have N := ihNext id parties _ _ w bit hw d'
      refine ⟨by rw [I.1]; exact N.1, fun e => ?_⟩
      by_cases hhd : e.run.head? = some h.size
      · obtain ⟨r, hr⟩ : ∃ r, e.run = h.size :: r := by
          cases hr : e.run with
          | nil => simp [hr] at hhd
          | cons a r => rw [hr] at hhd; simp only [List.head?_cons, Option.some.injEq] at hhd; exact ⟨r, by rw [hhd]⟩
        rw [Log.inside_push_self e hr, Log.outside_push_self e hhd, I.2]
        exact N.1
      · rw [Log.inside_push_ne e hhd, Log.outside_push_ne e hhd, I.1]
        exact N.2 e
    | wait wake senders =>
      simp only at hw
      exact absurd hw (walk_waits_not_done d next id parties _ _ _ bit)
    | _ =>
      simp only at hw
      exact absurd (under_done hw) (by simp)
  | last check =>
    intro id parties M h w bit hw d'
    rw [walk_last] at hw
    simp only [walk_last]
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw ⊢
      rw [lastMove_verifier] at hw
      simp only [lastMove_verifier]
      split at hw
      · rename_i e0 hf
        refine ⟨hw, fun e => ?_⟩
        rw [Array.find?_push, hf]
        exact hw
      · cases hw
    · cases hw

/-- A step that ends the run leaves its bit, or is the verifier's bit of the run itself, pushed. -/
theorem step_inl_log {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inl R) :
    R.bit = run.bit ∨ ∃ place result, pickOf first ms = some (.verifier, .output [] place result) ∧
      R.bit = result.isOk ∧ R.log = run.log.push ⟨[], place, .verifier, [],
        if result.isOk then ACCEPT else REJECT, run.log.size + run.waits⟩ := by
  unfold step at h
  split at h
  · split at h
    · cases h
    · cases h; exact .inl rfl
  · rename_i path place result hp
    cases path with
    | nil =>
      simp only [List.isEmpty_nil, ite_true, Sum.inl.injEq] at h
      subst h
      exact .inr ⟨place, result, hp, rfl, rfl⟩
    | cons _ _ => simp at h
  · cases h; exact .inl rfl
  · cases h; exact .inl rfl
  · split at h
    · cases h
    · cases h; exact .inl rfl

theorem toBit_push (L : Log) (e : Entry)
    (he : (e.run.isEmpty && e.sender == .verifier && e.receivers.isEmpty) = false) : toBit (L.push e) = toBit L := by
  unfold toBit
  simp only [Array.toList_push, List.reverse_append, List.reverse_cons, List.reverse_nil, List.nil_append,
    List.cons_append, List.findIdx?_cons, he]
  rw [if_neg (by simp)]
  generalize List.findIdx? (fun e => List.isEmpty e.run && e.sender == Party.verifier && e.receivers.isEmpty)
    L.toList.reverse = o
  cases o with
  | none => rfl
  | some j =>
    simp only [Option.map_some, Array.size_push, Nat.add_sub_add_right]
    rw [Array.extract_push]
    simp

theorem run_cons_of_head {e : Entry} {k : Nat} (h : e.run.head? = some k) : ∃ r, e.run = k :: r := by
  cases hr : e.run with
  | nil => simp [hr] at h
  | cons a r => rw [hr] at h; simp only [List.head?_cons, Option.some.injEq] at h; exact ⟨r, by rw [h]⟩

theorem resultOf_push (L : Log) (e : Entry) (hs : e.sender = .prover) : resultOf (L.push e) = resultOf L := by
  have h1 : toBit (shared (L.push e)) = toBit (shared L) := by
    rw [shared_push]
    split
    · exact toBit_push _ _ (by simp [hs])
    · rfl
  simp only [resultOf, h1]

theorem resultOf_push_congr (A B : Log) (e : Entry) (h : shared A = shared B) :
    resultOf (A.push e) = resultOf (B.push e) := by
  simp only [resultOf, shared_push, h]

end Stable

section After

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {S : Spec} {ppS : S.Params} {xS : S.Statement}

/-- **What the list verifier's walk says of entry `k`**: an accepted run read the entry's bit as accept, and a move
inside the entry's run is the entry verifier's. -/
theorem list_track (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (L : Log) (d : Device) :
    (∀ q, build (Spec.list specs) pp .verifier x () L d = .output [] q (.ok ()) →
      ∃ t, build S ppS .verifier xS () (L.inside k) d = .done (some ⟨ACCEPT, t⟩)) ∧
    ((build (Spec.list specs) pp .verifier x () L d).position.head? = some k →
      build (Spec.list specs) pp .verifier x () L d = (build S ppS .verifier xS () (L.inside k) d).under k) := by
  have hc : ∀ view : View Unit,
      (if view.held.accepts then pure () else throw LIST : Flock.V Unit) = .ok () →
      Held.accepts (view.held.extract 0 view.held.size) = true := by
    intro view hv
    rw [Array.extract_eq_self_of_le (Nat.le_refl _)]
    by_cases ha : view.held.accepts = true
    · exact ha
    · simp [ha, throw, throwThe, MonadExceptOf.throw] at hv
  have T := runs_track d (Spec.list specs).id (Spec.list specs).parties
    (fun view => if view.held.accepts then pure () else throw LIST) 0 hc specs pp x (fun i => i) L #[] none
    (Nat.le_refl _)
  have hlt : k < (entries specs pp x).length := by
    by_contra hc'
    rw [List.getElem?_eq_none (by omega)] at hk
    cases hk
  have T' := (all_iff _ specs pp x _).mp T k hlt
  have he : (entries specs pp x)[k] = ⟨S, ppS, xS⟩ := by
    rw [List.getElem?_eq_getElem hlt] at hk
    exact Option.some.inj hk
  rw [he] at T'
  simp only [Array.size_empty, Nat.zero_add] at T'
  exact T'

/-- **The list's state once entry `k`'s verifier has its bit**: the list's run has bit 0 and every entry before its
count, entry `k`'s verifier's walk on what the list verifier holds of entry `k` ends with a bit on every device, and
where that bit is accept, `G` holds of the entry's run in the list's. -/
def Done (S : Spec) (ppS : S.Params) (xS : S.Statement) (k : Nat) (device : Party → Nat → Device) (G : Run → Prop) (σ : State) : Prop :=
  σ.run.bit = false ∧ (∀ e ∈ σ.run.log, e.time < σ.run.log.size + σ.run.waits) ∧
    ∃ b : Option Stamped, (∀ d, build S ppS .verifier xS () ((holdsAt device σ .verifier).inside k) d = .done b) ∧
      ∀ t, b = some ⟨ACCEPT, t⟩ → G (resultOf (σ.run.log.inside k))

theorem done_next (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) {device : Party → Nat → Device}
    {G : Run → Prop} {σ : State} (hD : Done S ppS xS k device G σ) (turn : Turn) (r : Nat → Option ByteArray)
    (R : Run) (c : ByteArray)
    (hs : step (sendAt device σ turn) turn.first [(.verifier, listV specs pp x device σ r), (.prover, turn.move)]
      σ.run = .inr R) :
    Done S ppS xS k device G (nextOf device σ turn R c) := by
  obtain ⟨hbit, ht, b, hb, hG⟩ := hD
  have HN := holdsAt_next device σ turn R c .verifier ht
  have hlogN : (nextOf device σ turn R c).run.log = R.log := rfl
  rcases step_inr_log hs with ⟨hlog, -⟩ | ⟨q, mv, e, hp, hlog, -, -, hq, hpu⟩
  · refine ⟨(step_inr_bit hs).trans hbit, times_next ht hs, b, ?_, ?_⟩
    · rw [HN.1 hlog]; exact hb
    · rw [hlogN, hlog]; exact hG
  · have hnotk : q = .verifier → e.run.head? ≠ some k := by
      intro hqv hhd
      subst hqv
      have hm := pickOf_mem hp
      simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
      rcases hm with ⟨-, hm⟩ | ⟨hq', -⟩
      · have hpos := Pushed.position hpu
        have htop : Entry.top e = k := by
          obtain ⟨r', hr'⟩ := run_cons_of_head hhd
          unfold Entry.top; rw [hr']; rfl
        rw [hm, htop] at hpos
        have hu := (list_track hk _ _).2 hpos
        rw [hb] at hu
        have hmd : mv = .done b := hm.trans (by simpa [Move.under] using hu)
        rcases hpu with ⟨_, _, _, _, _, h1⟩ | ⟨_, _, h1⟩ <;> rw [hmd] at h1 <;> cases h1
      · cases hq'
    obtain ⟨e', hr, -, -, -, -, hH0, hH1⟩ := HN.2 e hlog
    refine ⟨(step_inr_bit hs).trans hbit, times_next ht hs, b, ?_, ?_⟩
    · have key : ∀ M : Log, (∀ d, build S ppS .verifier xS () (M.inside k) d = .done b) →
          ∀ d, build S ppS .verifier xS () (Log.inside (M.push e') k) d = .done b := by
        intro M hM d
        by_cases hhd : e'.run.head? = some k
        · obtain ⟨r', hr'⟩ := run_cons_of_head hhd
          rw [Log.inside_push_self e' hr']
          exact (walk_done_stable d (S.order ppS xS) S.id S.parties _ #[] none b (hM d) d).2 _
        · rw [Log.inside_push_ne e' hhd]; exact hM d
      cases hc : (e.sender == Party.verifier || e.receivers.contains .verifier)
      · rw [hH0 hc]; exact hb
      · rw [hH1 hc]; exact key _ hb
    · intro t hbt
      rw [hlogN, hlog]
      by_cases hhd : e.run.head? = some k
      · obtain ⟨r', hr'⟩ := run_cons_of_head hhd
        rw [Log.inside_push_self e hr']
        have hqp : q = .prover := by
          have hm := pickOf_mem hp
          simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
          rcases hm with ⟨hq', -⟩ | ⟨hq', -⟩
          · exact absurd hhd (hnotk hq')
          · exact hq'
        rw [resultOf_push _ { e with run := r' } (show e.sender = .prover by rw [hq, hqp])]
        exact hG t hbt
      · rw [Log.inside_push_ne e hhd]; exact hG t hbt

/-- **Once entry `k`'s verifier has its bit**, the list's game never has `EvL`. -/
theorem done_le (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (device : Party → Nat → Device) (P : Prover)
    (G : Run → Prop) : ∀ fuel σ, Done S ppS xS k device G σ → probL specs pp x k device P G fuel σ ≤ 0
  | 0, σ, hD => by simp [probL, gameOf, playOf, Game.prob, EvL, hD.1]
  | fuel + 1, σ, hD => by
    unfold probL
    rw [prob_two]
    refine (flipAvg_mono _ _ (fun _ => 0) fun r _ => ?_).trans (flipAvg_const _ 0).le
    change afterVal (EvL k G) (fun R => Game.avg fun c : Flip (P.turn device σ).flip =>
        probL specs pp x k device P G fuel (nextOf device σ (P.turn device σ) R c.bytes))
      (step (sendAt device σ (P.turn device σ)) (P.turn device σ).first
        [(.verifier, listV specs pp x device σ r), (.prover, (P.turn device σ).move)] σ.run) ≤ 0
    cases hs : step (sendAt device σ (P.turn device σ)) (P.turn device σ).first
        [(.verifier, listV specs pp x device σ r), (.prover, (P.turn device σ).move)] σ.run with
    | inl R =>
      have hE : ¬ EvL k G R := by
        rintro ⟨hb1, hng⟩
        rcases step_inl_log hs with hb | ⟨place, result, hp, hb, hlog⟩
        · rw [hb, hD.1] at hb1; cases hb1
        · have hm := pickOf_mem hp
          simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
          rcases hm with ⟨-, hm⟩ | ⟨hq', -⟩
          · rw [hb1] at hb
            cases result with
            | error _ => simp [Except.isOk, Except.toBool] at hb
            | ok u =>
              obtain ⟨t, ht⟩ := (list_track hk _ _).1 place hm.symm
              obtain ⟨-, -, b, hbD, hG⟩ := hD
              rw [hbD] at ht
              injection ht with ht'
              rw [hlog, Log.inside_push_ne _ (by simp)] at hng
              exact hng (hG t ht')
          · cases hq'
      simp [afterVal, Game.prob, hE]
    | inr R =>
      refine (Game.avg_mono fun c => ?_).trans (Game.avg_const 0).le
      exact done_le hk device P G fuel _ (done_next hk hD _ r R c.bytes hs)

variable (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {device : Party → Nat → Device} {P : Prover} {σL σS : State}
  (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)

include hk hv h in
/-- **Once entry `k`'s run ends**, the list's game has `EvL` with probability at most the entry's end has `EvS`. -/
theorem inv_after (G : Run → Prop) (hJ : Inv S ppS xS device σL σS) (ρ : Nat → Option ByteArray) (c : ByteArray)
    (RS RL : Run) (hρ : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρ n).isSome)
    (hs : stepS specs pp x k device P S ppS xS σL σS ρ = .inl RS)
    (hl : stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c) = .inr RL) (fuel : Nat) :
    probL specs pp x k device P G fuel (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip)) ≤
      Game.prob (EvS G) (.ret RS) PUnit.unit := by
  by_cases hE : EvS G RS
  · exact (Game.prob_le_one _ _ _).trans (by simp [Game.prob, hE])
  refine (done_le hk device P G fuel _ ?_).trans (by simp)
  obtain ⟨place, result, hout, hbS, hlogS, hlogL⟩ :=
    (one_end hk hv h (inv_nd S ppS xS hJ (fun _ => none)) ρ hρ c RS hs).2 RL hl
  have HN := holdsAt_next device σL (plan specs pp x k device P σL).turn RL
    (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip) .verifier hJ.2.1
  obtain ⟨e', hr, hpl, hsd, hrc, hby, -, hH1⟩ := HN.2 _ hlogL
  refine ⟨(step_inr_bit hl).trans hJ.1, times_next hJ.2.1 hl, some ⟨e'.bytes, e'.time⟩, fun d => ?_, ?_⟩
  · rw [hH1 (by simp), Log.inside_push_self e' (r := []) hr,
      ← holdsAt_entry device σL σS k h.shared h.arrival]
    have hw := walk_bit _ (S.order ppS xS) S.id S.parties _ #[] none place result { e' with run := [] } rfl hpl hsd hrc
      hout
    exact (walk_done_stable _ (S.order ppS xS) S.id S.parties _ #[] none _ hw d).1
  · intro t hbt
    simp only [Option.some.injEq, Stamped.mk.injEq] at hbt
    have hacc : (if result.isOk then ACCEPT else REJECT) = ACCEPT := hby.symm.trans hbt.1
    have hok : result.isOk = true := by
      cases hr' : result.isOk
      · rw [hr'] at hacc
        simp [ACCEPT, REJECT] at hacc
      · rfl
    have hG : G (resultOf RS.log) := by
      by_contra hn
      exact hE ⟨hbS.trans hok, hn⟩
    have hin : RL.log.inside k = (σL.run.log.inside k).push ⟨[], place, .verifier, [],
        if result.isOk then ACCEPT else REJECT, σS.run.log.size + σS.run.waits⟩ := by
      rw [hlogL]; exact Log.inside_push_self _ rfl
    show G (resultOf (RL.log.inside k))
    rw [hin, ← resultOf_push_congr _ _ _ h.shared, ← hlogS]
    exact hG

omit hv h in
include hk hv in
theorem invariant_inv (G : Run → Prop) : Invariant specs pp x k device P S ppS xS G (Inv S ppS xS device) where
  nd := fun _ _ hJ _ b => inv_nd S ppS xS hJ _ b
  bit := fun _ _ hJ => hJ.1
  acc := fun _ _ hJ h r place result hout => absurd hout (inv_acc S ppS xS hk hv h hJ r place result)
  next := fun _ _ ρ c RS RL hJ _ _ hs hl => inv_next S ppS xS hJ ρ c RS RL hs hl
  after := fun _ _ ρ c RS RL hJ h hρ hs hl fuel => inv_after hk hv h G hJ ρ c RS RL hρ hs hl fuel

end After

/-- **A list is sound for what entry `k` is sound for**, where entry `k` is between the verifier and the prover in
that order. -/
theorem listSoundFor (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (G : Run → Prop) (δ : ℝ≥0∞) (h2 : ∀ S ∈ specs, ∀ p ∈ S.parties, p = .prover ∨ p = .verifier) :
    Specs.All (fun S ppS xS j => j = k → S.parties = [.verifier, .prover] →
      (∀ device fuel, S.SoundFor ppS xS device fuel (fun run => G (resultOf run.log)) δ) →
      Specs.All (fun S' pp' x' j' => j' ≠ k → ∀ i, Uses S' pp' x' i → ¬ Uses S ppS xS i) specs pp x 0 →
      ∀ device fuel, (Spec.list specs).SoundFor pp x device fuel (fun run => G (resultOf (run.log.inside k))) δ)
      specs pp x 0 := by
  have H := (all_iff _ specs pp x 0).mp (listSoundFor_of_invariant specs pp x k G δ h2)
  refine (all_iff _ specs pp x 0).mpr fun j hj hjk hparts hS hall => ?_
  refine H j hj hjk hparts hS hall fun device P => ?_
  rw [Nat.zero_add] at hjk
  subst hjk
  have hk : (entries specs pp x)[j]? =
      some ⟨(entries specs pp x)[j].1, (entries specs pp x)[j].2.1, (entries specs pp x)[j].2.2⟩ := by
    rw [List.getElem?_eq_getElem hj]
  exact ⟨_, inv_empty _ _ _, invariant_inv hk (by rw [hparts]; rfl) G⟩

end Core.Spec.ListSim
