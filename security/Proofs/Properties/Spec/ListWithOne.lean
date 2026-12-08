module

public import Proofs.Properties.Spec.ListWithAgree

/-!
# A list's soundness from an entry's where entries have attesters: one step

One step of the simulation where entries have attesters (`one_step`): where the entry's step and the list's, on the
coins the two share, both go on, the simulation goes on at the next states.
-/

@[expose] public section

namespace Core.Spec.ListWith

open Verity ListSim Properties.Spec.Loop

/-- A message any party's walk sends is of an id its order names. -/
theorem walk_spec_of (q : Party) (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held) (w : Option Waits) (run : Path)
      (place : Nat) (rs : List Party) (bytes : ByteArray) (spec : String) (pg : Option String) (kp : Bool),
    O.walk q d id parties g M h w = .send run place rs bytes spec pg kp → spec = id ∨ Names spec O := by
  induction O with
  | round m next ih =>
    intro id parties g M h w run place rs bytes spec pg kp hw
    rw [walk_round_of] at hw
    split at hw
    · exact (ih none id parties g M _ w run place rs bytes spec pg kp hw).imp_right (Names.round m next none)
    · rcases w with _ | ⟨wake, senders⟩
      · simp only at hw
        split at hw
        · rename_i mv hs
          subst hw
          cases hM : M.message h.size with
          | none =>
            rcases step_move_none hM hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
            exact .inl rfl
          | some e => obtain ⟨_, h1⟩ := step_move_some hM hs; cases h1
        · rename_i r' L' h' _
          exact (ih r' id parties g L' h' none run place rs bytes spec pg kp hw).imp_right (Names.round m next r')
      · cases hw
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties g M h w run place rs bytes spec pg kp hw
    rw [walk_run_of] at hw
    by_cases hc : rparties.contains q = true
    · simp only [hc, ite_true] at hw
      generalize hx : inner.walk q d rid rparties (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none = y at hw
      rcases y with ⟨run', place', rs', bytes', spec', pg', kp'⟩ | _ | _ | _ | _ | _
      · simp only [Move.under, Move.send.injEq] at hw
        obtain ⟨-, -, -, -, rfl, -, -⟩ := hw
        rcases ihInner rid rparties _ _ #[] none run' place' rs' bytes' spec' pg' kp' hx with rfl | hn
        · exact .inr (Names.here input rparties inner next)
        · exact .inr (Names.inner rid input rparties inner next hn)
      all_goals first
        | (simp [Move.under] at hw; done)
        | exact (ihNext id parties g _ _ _ run place rs bytes spec pg kp hw).imp_right
            (Names.next rid input rparties inner next)
    · simp only [hc, Bool.false_eq_true, ite_false] at hw
      exact (ihNext id parties g _ _ _ run place rs bytes spec pg kp hw).imp_right
        (Names.next rid input rparties inner next)
  | last check =>
    intro id parties g M h w run place rs bytes spec pg kp hw
    rw [walk_last_of] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rcases lastMove_real q d id check M h (by rw [hw]; rfl) with ⟨_, _, _, ha⟩ | ⟨_, _, ho⟩
      · rw [hw] at ha; cases ha
      · rw [hw] at ho; cases ho
    · cases hw

theorem entryMoveOf_spec (q : Party) (E : (S : Spec) × S.Params × S.Statement) (o : String → ByteArray) (j : Nat)
    (held : Log) (d : Device) {run : Path} {place : Nat} {rs : List Party} {bytes : ByteArray} {spec : String}
    {pg : Option String} {kp : Bool} (hs : entryMoveOf q E o j held d = .send run place rs bytes spec pg kp) :
    Uses E.1 E.2.1 E.2.2 spec := by
  unfold entryMoveOf at hs
  split at hs
  · cases q with
    | prover => cases hs
    | verifier => exact walk_spec_of _ d _ _ _ _ _ _ _ _ _ _ _ _ _ _ hs
    | attester n => exact walk_spec_of _ d _ _ _ _ _ _ _ _ _ _ _ _ _ _ hs
  · cases hs

/-- A message a party's move outside entry `k` sends is of an id of an entry besides `k`. -/
theorem partyMove_send (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (device : Party → Nat → Device) (q : Party) (σ : State) (o : String → ByteArray) (r : Nat → Option ByteArray)
    {run : Path} {place : Nat} {rs : List Party} {bytes : ByteArray} {spec : String} {pg : Option String} {kp : Bool}
    (hs : partyMove specs pp x k device q σ o r (.wait none []) = .send run place rs bytes spec pg kp) :
    ∃ j, ∃ hj : j < (entries specs pp x).length, j ≠ k ∧
      Uses (entries specs pp x)[j].1 (entries specs pp x)[j].2.1 (entries specs pp x)[j].2.2 spec := by
  unfold partyMove at hs
  cases hf : firstAt (movesOf specs pp x k device q σ o r (.wait none [])) with
  | none => simp [ahead, hf] at hs
  | some jb =>
    obtain ⟨j, b⟩ := jb
    obtain ⟨hj, hb, hp, _⟩ := (movesOf_some specs pp x k device q o σ r _ j b).mp hf
    have hjk : j ≠ k := by rintro rfl; rw [hb, if_pos rfl] at hp; cases hp
    simp only [ahead, hf, Option.map_some, Option.getD_some] at hs
    rw [if_neg hjk] at hb
    rcases b with ⟨run', pl, rs', by', sp', pg', kp'⟩ | _ | _ | _ | _ | _ <;> simp [Move.under] at hs
    obtain ⟨-, -, -, -, rfl, -, -⟩ := hs
    exact ⟨j, hj, hjk, entryMoveOf_spec _ _ _ _ _ _ hb.symm⟩

theorem randOf_some (need : Party → Nat) (coins : ByteArray) :
    ∀ (qs : List Party) (off : Nat) (q : Party), q ∈ qs → (randOf need coins qs off q (need q)).isSome
  | [], _, _, h => absurd h List.not_mem_nil
  | a :: qs, off, q, h => by
    unfold randOf
    by_cases hq : q = a
    · simp [hq]
    · simp only [hq, ite_false]
      exact randOf_some need coins qs _ q ((List.mem_cons.mp h).resolve_left hq)

theorem step_of_aborts {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {f : Bool}
    {L : List (Party × Move)} {run : Run} {q : Party} {mv : Move} (h : pickOf f L = some (q, mv))
    (ha : aborts mv = true) : ∃ R, step send f L run = .inl R := by
  unfold step
  rw [h]
  rcases mv with _ | _ | _ | _ | _ | _ <;> simp [aborts] at ha
  exact ⟨_, rfl⟩

/-- **Where party `q`'s move in entry `k` passes**, its move in the list is the
simulation's, or the simulation's is the wait and the list's no move but an abort; the verifier's move in entry `k`
must not be done. -/
theorem party_wait (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (device : Party → Nat → Device) (q : Party) (hq : q ≠ .prover) (σ : State) (turn : Turn)
    (hkl : k < (entries specs pp x).length) (r : Nat → Option ByteArray)
    (hp : passes (entryK specs pp x k device q σ turn hkl (fun _ => none)) = true)
    (hnd : q = .verifier → ∀ b, entryK specs pp x k device q σ turn hkl (fun _ => none) ≠ .done b) :
    listMove specs pp x device q σ turn r = partyMove specs pp x k device q σ turn.observed r (.wait none []) ∨
      (partyMove specs pp x k device q σ turn.observed r (.wait none []) = .wait (some 0) [] ∧
        (real (listMove specs pp x device q σ turn r) = true → aborts (listMove specs pp x device q σ turn r) = true)) := by
  have LM := listMove_of specs pp x k device q hq σ turn hkl r
  have hek : entryK specs pp x k device q σ turn hkl r = entryK specs pp x k device q σ turn hkl (fun _ => none) :=
    entryMoveOf_at_rand device q turn.observed σ r _ k (passes_not_flip hp)
  have hsw := firstAt_swap_of specs pp x k device q turn.observed σ r (entryK specs pp x k device q σ turn hkl r)
    (.wait none []) (by rw [hek]; exact hp) rfl
  cases hf : firstAt (movesOf specs pp x k device q σ turn.observed r (.wait none [])) with
  | some jb =>
    obtain ⟨j, b⟩ := jb
    left
    rw [hf] at hsw
    rw [LM.1 (b.under j) (by simp [ahead, hsw])]
    simp [partyMove, ahead, hf]
  | none =>
    right
    rw [hf] at hsw
    refine ⟨by simp [partyMove, ahead, hf], fun hrl => ?_⟩
    rcases LM.2.2 (by simp [ahead, hsw]) hrl with ⟨path, place, reason, ha⟩ | ⟨hv, result, ho⟩
    · rw [ha]; rfl
    · exfalso
      have hw : ∃ w s, entryK specs pp x k device q σ turn hkl r = .wait w s := by
        rw [hek]
        rcases hE : entryK specs pp x k device q σ turn hkl (fun _ => none) with _ | _ | _ | _ | ⟨w, s⟩ | b
        all_goals simp only [hE, passes, Bool.false_eq_true] at hp
        · exact ⟨w, s, rfl⟩
        · exact absurd hE (hnd hv b)
      obtain ⟨w, s, hws⟩ := hw
      have hany : (movesOf specs pp x k device q σ turn.observed r (entryK specs pp x k device q σ turn hkl r)).any
          (fun (_, m) => m matches .wait _ _) = true := by
        simp only [movesOf, List.any_map, List.any_eq_true]
        refine ⟨((entries specs pp x)[k], k), List.mem_zipIdx_iff_getElem?.mpr (by simp [hkl]), ?_⟩
        simp [hws]
      obtain ⟨wake, senders, hl⟩ := LM.2.1 (by simp [ahead, hsw]) hany
      rw [hl] at hrl; cases hrl

section Entry

variable (S : Spec) (ppS : S.Params) (xS : S.Statement) (device : Party → Nat → Device) (σS : State)

theorem entryAt_out {turn : Turn} {r : Nat → Option ByteArray} {q : Party} (hq : q ∉ S.parties) :
    entryAt S ppS xS device σS turn r q = .done none := by
  unfold entryAt
  rw [if_neg (fun h => hq (List.contains_iff_mem.mp h))]

theorem entryAt_mem {turn : Turn} {r : Nat → Option ByteArray} {q : Party}
    (h : ∀ b, entryAt S ppS xS device σS turn r q ≠ .done b) : q ∈ S.parties := by
  by_contra hq
  exact h none (entryAt_out S ppS xS device σS hq)

theorem entryAt_turn {turn turn' : Turn} (ho : turn.observed = turn'.observed) (r : Nat → Option ByteArray) {q : Party}
    (hq : q ≠ .prover) : entryAt S ppS xS device σS turn r q = entryAt S ppS xS device σS turn' r q := by
  unfold entryAt
  cases q with
  | prover => exact absurd rfl hq
  | verifier => rfl
  | attester n => simp only [moveAt, ho]

/-- A message an honest party of entry `k` sends in its game is of an id the entry uses. -/
theorem entryAt_spec {turn : Turn} {r : Nat → Option ByteArray} {q : Party} (hq : q ≠ .prover) {run : Path}
    {place : Nat} {rs : List Party} {bytes : ByteArray} {spec : String} {pg : Option String} {kp : Bool}
    (hs : entryAt S ppS xS device σS turn r q = .send run place rs bytes spec pg kp) : Uses S ppS xS spec := by
  unfold entryAt at hs
  split at hs
  · cases q with
    | prover => exact absurd rfl hq
    | verifier => exact walk_spec_of _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hs
    | attester n => exact walk_spec_of _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hs
  · cases hs

end Entry

theorem movesBy_congr {hs : List Party} {a a' : Party → Move} (m : Move) (h : ∀ q ∈ hs, q ≠ .prover → a q = a' q) :
    movesBy hs a m = movesBy hs a' m := by
  unfold movesBy
  refine List.map_congr_left fun q hq => ?_
  by_cases hp : q = .prover
  · simp [hp]
  · simp only [hp, ite_false]
    rw [h q ((List.mem_append.mp hq).resolve_right (by simpa using hp)) hp]

theorem inEntry_under_ne {j k : Nat} (hjk : j ≠ k) (b : Move) : inEntry k (b.under j) = false := by
  rcases b with _ | _ | _ | _ | _ | _ <;> simp [Move.under, inEntry, hjk]

theorem sendAt_turnOf (specs : List Spec) (device : Party → Nat → Device) (σS σL : State) (p : Plan)
    (h : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits) :
    sendAt device σS (turnOf specs p) = sendAt device σL p.turn := by
  funext q spec pg bytes
  cases pg <;> simp [sendAt, turnOf, h]

section Next

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover)

theorem replay_cons (now prev : Seen) (rest : List Seen) :
    replay specs pp x k device P (now :: prev :: rest) =
      advance specs pp x k device (replay specs pp x k device P (prev :: rest))
        (plan specs pp x k device P (replay specs pp x k device P (prev :: rest))) prev now := rfl

theorem advance_run_ran (σ : State) (p : Plan) (prev now : Seen)
    (hran : now.messages = prev.messages + 1 ∧ p.kind ≠ .junk) :
    (advance specs pp x k device σ p prev now).run = entryStep k σ p.toListSim prev now := by
  simp only [advance, hran, ne_eq, not_false_eq_true, and_self, ite_true]

theorem advance_run_list (σ : State) (p : Plan) (prev now : Seen)
    (hran : ¬ (now.messages = prev.messages + 1 ∧ p.kind ≠ .junk)) :
    (advance specs pp x k device σ p prev now).run =
      match listStep specs pp x k device σ p.turn (randOf p.need now.coins (honest specs) 0) with
      | .inl run | .inr run => run := by
  simp only [advance, hran, ite_false]
  rfl

/-- **The rebuilt list state agrees with the list game's next one** where their runs agree. -/
theorem agree_next {inK : Party → Prop} {uses : String → Prop} {τ σL : State} (hA : Agree k inK uses τ σL)
    (hP : ¬ inK .prover) (p : Plan) (prev now : Seen) (RL : Run)
    (hlog : List.Forall₂ (Same k) (advance specs pp x k device τ p prev now).run.log.toList RL.log.toList)
    (hw : (advance specs pp x k device τ p prev now).run.waits = RL.waits)
    (hkp : ∀ q id, ¬ (inK q ∧ uses id) →
      lookup (advance specs pp x k device τ p prev now).run.kept q id = lookup RL.kept q id) :
    Agree k inK uses (advance specs pp x k device τ p prev now)
      (nextOf device σL p.turn RL (back now.coins (p.needs specs) p.turn.flip)) where
  log := hlog
  waits := hw
  kept := hkp
  arrival := by
    funext t q
    simp only [advance, nextOf, forall₂_size hA.log, hA.waits, hA.arrival]
  seen := by simp only [advance, nextOf, seenAt_agree device hA hP, hA.seen]
  coins := rfl

end Next

section RelNext

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  {σL σS : State} (h : Rel specs pp x k S (Uses S ppS xS) device P σL σS)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)

include h hdisj

/-- **The simulation goes on where both steps make the same move**, the entry's inside entry `k` of the list's. -/
theorem rel_next_same (q : Party) (mv : Move) (hq : q = .prover ∨ (q ∈ S.parties ∧ q ≠ .prover))
    (hkind : (plan specs pp x k device P σL).kind ≠ .junk)
    (hpq : q = .prover → (plan specs pp x k device P σL).kind = .forward ∧
      (plan specs pp x k device P σL).turn.move = mv.under k)
    (hvq : q ≠ .prover → ∀ run place rs bytes spec pg kp, mv = .send run place rs bytes spec pg kp →
      Uses S ppS xS spec)
    (RS RL : Run) (e : Entry) (hRS : RS.log = σS.run.log.push e)
    (hRL : RL.log = σL.run.log.push { e with run := k :: e.run }) (hwS : RS.waits = σS.run.waits)
    (hwL : RL.waits = σL.run.waits) (hes : e.sender = q) (het : e.time = σS.run.log.size + σS.run.waits)
    (hkS : RS.kept = keptMv q mv e σS.run.kept) (hkL : RL.kept = keptMv q mv e σL.run.kept)
    (c : ByteArray) :
    Rel specs pp x k S (Uses S ppS xS) device P
      (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c) := by
  have hc := h.count
  have hP : ¬ (Party.prover ∈ S.parties ∧ Party.prover ≠ .prover) := fun hp => hp.2 rfl
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [nextOf]
    rw [hRS, hRL, inside_push_in, shared_push, shared_push, h.shared]
  · simp only [nextOf, hRS, hRL, hwS, hwL, Array.size_push]
    omega
  · intro q' hq' hq'p id hu
    simp only [nextOf]
    rw [hkS, hkL]
    unfold keptMv
    split
    · rw [lookup_cons, lookup_cons]
      split
      · rfl
      · exact h.kept q' hq' hq'p id hu
    · exact h.kept q' hq' hq'p id hu
  · intro q' hq' hq'p t
    simp only [nextOf, turnOf]
    rw [hc]
    split
    · rfl
    · exact h.arrival q' hq' hq'p t
  · show Agree k _ (Uses S ppS xS) (replay specs pp x k device P
      (seenAt device (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c) :: seenAt device σS ::
        σS.seen)) _
    rw [replay_cons, plan_agree specs pp x k device P h.replay hdisj hP]
    have hran : (seenAt device (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c)).messages =
        (seenAt device σS).messages + 1 ∧ (plan specs pp x k device P σL).kind ≠ .junk :=
      ⟨by simp [seenAt, nextOf, hRS], hkind⟩
    obtain ⟨hl, hw, hk⟩ := entryStep_push device k (replay specs pp x k device P (seenAt device σS :: σS.seen)) σS
      (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c)
      (plan specs pp x k device P σL).toListSim e hRS hwS het
    refine agree_next specs pp x k device h.replay hP _ _ _ RL ?_ ?_ ?_
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hl, hRL]
      refine forall₂_push h.replay.log ?_
      unfold entryOf
      split
      · exact .inl rfl
      · rename_i hnp
        simp only [not_or] at hnp
        exact .inr ⟨⟨rfl, by simp, by simp⟩, ⟨rfl, hnp.1, hnp.2⟩, rfl⟩
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hw, hwL]; exact h.replay.waits
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hk]
      intro q' id hq'
      rcases hq with rfl | ⟨hqS, hqp⟩
      · obtain ⟨hfw, hm⟩ := hpq rfl
        rw [hkL]
        unfold keptOf keptMv
        simp only [Plan.toListSim]
        rw [hfw, hm]
        rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | _ | _ | _ | _ | _
        · cases kp
          · exact h.replay.kept q' id hq'
          · simp only [Move.under, hes, ite_true]
            exact lookup_agree_cons h.replay.kept _ q' id hq'
        all_goals exact h.replay.kept q' id hq'
      · rw [keptOf_not_prover _ _ _ (by rw [hes]; exact hqp), hkL]
        unfold keptMv
        split
        · rename_i run place rs bytes spec pg
          rw [lookup_cons]
          split
          · rename_i hc'
            obtain ⟨rfl, rfl⟩ := hc'
            exact absurd ⟨⟨hqS, hqp⟩, hvq hqp run place rs bytes _ pg true rfl⟩ hq'
          · exact h.replay.kept q' id hq'
        · exact h.replay.kept q' id hq'

/-- **The simulation goes on where the entry's step is its own** (the prover's message to no one, or a wait) and the
list's makes no move inside entry `k`, the one the rebuilt list's step makes. -/
theorem rel_next_out (RS RL : Run) (c : ByteArray)
    (hJ : (plan specs pp x k device P σL).kind = .junk ∨ RS.log = σS.run.log)
    (hS : (∃ e : Entry, RS.log = σS.run.log.push e ∧ e.sender = .prover ∧ e.receivers = [] ∧
        RS.waits = σS.run.waits ∧ RS.kept = σS.run.kept) ∨
      (RS.log = σS.run.log ∧ RS.waits = σS.run.waits + 1 ∧ RS.kept = σS.run.kept))
    (hRL : listStep specs pp x k device σL (plan specs pp x k device P σL).turn
      (randOf (plan specs pp x k device P σL).need c (honest specs) 0) = .inr RL)
    (hout : RL.log.size + RL.waits = σL.run.log.size + σL.run.waits + 1 ∧ Log.inside RL.log k = Log.inside σL.run.log k ∧
      ∀ q, q ≠ .prover → ∀ id, Uses S ppS xS id → lookup RL.kept q id = lookup σL.run.kept q id) :
    Rel specs pp x k S (Uses S ppS xS) device P
      (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c) := by
  have hc := h.count
  have hP : ¬ (Party.prover ∈ S.parties ∧ Party.prover ≠ .prover) := fun hp => hp.2 rfl
  obtain ⟨hcL, hinL, hkL⟩ := hout
  have hsS : shared RS.log = shared σS.run.log ∧ RS.log.size + RS.waits = σS.run.log.size + σS.run.waits + 1 ∧
      RS.kept = σS.run.kept := by
    rcases hS with ⟨e, h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3⟩
    · exact ⟨by rw [h1, shared_push_hidden _ _ h2 h3], by simp [h1, h4]; omega, h5⟩
    · exact ⟨by rw [h1], by simp [h1, h2]; omega, h3⟩
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [nextOf]
    rw [hsS.1, hinL, h.shared]
  · simp only [nextOf]
    omega
  · intro q hq hqp id hu
    simp only [nextOf]
    rw [hsS.2.2, hkL q hqp id hu]
    exact h.kept q hq hqp id hu
  · intro q hq hqp t
    simp only [nextOf, turnOf]
    rw [hc]
    split
    · rfl
    · exact h.arrival q hq hqp t
  · show Agree k _ (Uses S ppS xS) (replay specs pp x k device P
      (seenAt device (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c) :: seenAt device σS ::
        σS.seen)) _
    rw [replay_cons, plan_agree specs pp x k device P h.replay hdisj hP]
    have hran : ¬ ((seenAt device (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c)).messages =
        (seenAt device σS).messages + 1 ∧ (plan specs pp x k device P σL).kind ≠ .junk) := by
      rintro ⟨hm, hk⟩
      rcases hJ with hJ | hJ
      · exact hk hJ
      · simp [seenAt, nextOf, hJ] at hm
    have hsend := sendAt_count device (replay specs pp x k device P (seenAt device σS :: σS.seen)) σL
      (by rw [forall₂_size h.replay.log, h.replay.waits]) (plan specs pp x k device P σL).turn
    have hmv : (fun q => partyMove specs pp x k device q (replay specs pp x k device P (seenAt device σS :: σS.seen))
        (plan specs pp x k device P σL).turn.observed
        (randOf (plan specs pp x k device P σL).need c (honest specs) 0 q) (.wait none [])) =
        (fun q => partyMove specs pp x k device q σL (plan specs pp x k device P σL).turn.observed
          (randOf (plan specs pp x k device P σL).need c (honest specs) 0 q) (.wait none [])) :=
      funext fun q => partyMove_agree specs pp x k device h.replay hdisj q _ _ _
    rw [listStep_eq] at hRL
    obtain ⟨R', hR', hl, hw, hk⟩ := step_agree h.replay.log h.replay.waits h.replay.kept hRL
    have hrun : (advance specs pp x k device (replay specs pp x k device P (seenAt device σS :: σS.seen))
        (plan specs pp x k device P σL) (seenAt device σS)
        (seenAt device (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c))).run = R' := by
      rw [advance_run_list specs pp x k device _ _ _ _ hran]
      have : listStep specs pp x k device (replay specs pp x k device P (seenAt device σS :: σS.seen))
          (plan specs pp x k device P σL).turn
          (randOf (plan specs pp x k device P σL).need
            (seenAt device (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c)).coins
            (honest specs) 0) = .inr R' := by
        rw [listStep_eq]
        rw [show (seenAt device (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c)).coins = c
          from rfl, hmv, hsend]
        exact hR'
      rw [this]
    refine agree_next specs pp x k device h.replay hP _ _ _ RL ?_ ?_ ?_
    · rw [hrun]; exact hl
    · rw [hrun]; exact hw
    · rw [hrun]; exact hk

end RelNext

end Core.Spec.ListWith
