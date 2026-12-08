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

section OneStep

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hP : Party.prover ∈ S.parties)
  (hLP : Party.prover ∈ (Spec.list specs).parties) (hSH : ∀ q ∈ S.parties, q ≠ .prover → q ∈ honest specs)
  {σL σS : State} (h : Rel specs pp x k S (Uses S ppS xS) device P σL σS)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)

local notation "Pl" => plan specs pp x k device P σL
local notation "TS" => turnOf specs (plan specs pp x k device P σL)

variable
  (hnd : ∀ b, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) .verifier ≠ .done b)
  (ρS ρL : Party → Nat → Option ByteArray) (c : ByteArray)
  (hρS : ∀ q ∈ S.parties, q ≠ .prover → ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q = .flip n →
    (ρS q n).isSome)
  (hρL : ∀ q ∈ honest specs, ∀ n, listMove specs pp x device q σL (plan specs pp x k device P σL).turn (fun _ => none) = .flip n →
    (ρL q n).isSome)
  (hρ1 : ∀ q ∈ honest specs, belowOf specs pp x k device q σL (plan specs pp x k device P σL).turn.observed = false →
    ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q = .flip n → ρL q = ρS q)
  (hρ2 : ∀ q ∈ honest specs, (belowOf specs pp x k device q σL (plan specs pp x k device P σL).turn.observed = true ∨
    ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q ≠ .flip n) →
    ρL q = randOf (plan specs pp x k device P σL).need c (honest specs) 0 q)

include hk hP hLP hSH h hdisj hnd hρS hρL hρ1 hρ2

/-- **One step of the simulation**, coin for coin: where the entry's step on its honest parties' randomness `ρS` goes
on, and the list's on the randomness the two share, `ρL`, goes on, the simulation goes on at the next states, the
entry's prover's device having flipped `c`. -/
theorem one_step (RS RL : Run)
    (h1 : step (sendAt device σS TS) (TS).first
      (S.parties.map fun q => (q, moveAt (fun q g => build S ppS q xS g) device σS TS (ρS q) q)) σS.run = .inr RS)
    (h2 : step (sendAt device σL (Pl).turn) (Pl).turn.first
      ((Spec.list specs).parties.map fun q =>
        (q, moveAt (fun q g => build (Spec.list specs) pp q x g) device σL (Pl).turn (ρL q) q)) σL.run = .inr RL) :
    Rel specs pp x k S (Uses S ppS xS) device P
      (nextOf device σL (Pl).turn RL (back c ((Pl).needs specs) (Pl).turn.flip))
      (nextOf device σS TS RS c) := by
  have hkl := k_lt_of hk
  have hh : ∀ q, q ≠ .prover → ∀ t r, entryK specs pp x k device q σL t hkl r = entryAt S ppS xS device σS t r q :=
    fun q hq t r => entryK_eq hk h.shared h.count h.kept h.arrival hq t r
  have hqh : ∀ q ∈ honest specs, q ≠ .prover := fun q hq hp => prover_not_honest specs (hp ▸ hq)
  have hsend : ∀ q spec pg bytes, sendAt device σS TS q spec pg bytes = sendAt device σL (Pl).turn q spec pg bytes :=
    fun q spec pg bytes => by rw [sendAt_turnOf specs device σS σL _ h.count]
  have h1' : step (sendAt device σS TS) (TS).first
      (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) σS.run = .inr RS := by
    rw [step_entry hP hSH] at h1
    rw [← h1]
    congr 1
    exact movesBy_congr _ fun q _ hqp =>
      entryAt_turn S ppS xS device σS (turn := (Pl).turn) (turn' := TS) rfl (ρS q) hqp
  have h2' : step (sendAt device σL (Pl).turn) (Pl).turn.first
      (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) σL.run =
        .inr RL := by
    rw [list_step specs hLP] at h2
    exact h2
  have outPick : ∀ q mv, (q, mv) ∈ movesBy (honest specs) (fun q => partyMove specs pp x k device q σL
        (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q) (.wait none [])) (Pl).turn.move →
      real mv = true → (q = .prover → inEntry k mv = false) →
      inEntry k mv = false ∧ ∀ run' place rs bytes spec pg, q ≠ .prover →
        mv = .send run' place rs bytes spec pg true → ¬ Uses S ppS xS spec := by
    intro q mv hmem hr hpv
    obtain ⟨_, h2m⟩ := mem_movesBy.mp hmem
    simp only at h2m
    by_cases hqp : q = .prover
    · exact ⟨hpv hqp, fun _ _ _ _ _ _ h => absurd hqp h⟩
    · simp only [hqp, ite_false] at h2m
      subst h2m
      obtain ⟨j, b, hjk, _, hb⟩ := partyMove_under specs pp x k device q σL _ _ hr
      refine ⟨by rw [hb]; exact inEntry_under_ne hjk b, fun run' place rs bytes spec pg _ hs => ?_⟩
      obtain ⟨j', hj', hj'k, hu⟩ := partyMove_send specs pp x k device q σL _ _ hs
      exact hdisj _ j' (List.mem_zipIdx_iff_getElem?.mpr (List.getElem?_eq_getElem hj')) hj'k spec hu
  have hrE : ∀ q ∈ honest specs, belowOf specs pp x k device q σL (Pl).turn.observed = true →
      ∀ n, partyMove specs pp x k device q σL (Pl).turn.observed (fun _ => none) (.wait none []) = .flip n →
        (ρL q n).isSome := by
    intro q hq hbq n hn
    rw [hρ2 q hq (.inl hbq)]
    have : (Pl).need q = n := by
      show needOf specs pp x k device σL (Pl).turn.observed q = n
      simp only [needOf, hn]
    rw [← this]
    exact randOf_some _ _ _ _ q hq
  have same : ∀ q mv,
      pickOf (TS).first (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) =
        some (q, mv) →
      pickOf (Pl).turn.first
          (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) =
        some (q, mv.under k) →
      (Pl).kind ≠ .junk → (q = .prover → (Pl).kind = .forward ∧ (Pl).turn.move = mv.under k) →
      Rel specs pp x k S (Uses S ppS xS) device P
        (nextOf device σL (Pl).turn RL (back c ((Pl).needs specs) (Pl).turn.flip)) (nextOf device σS TS RS c) := by
    intro q mv hS hL hkind hpq
    obtain ⟨e, hRS, hRL, hwS, hwL, hes, het, _, hkS, hkL⟩ := same_inr (hsend q) h.count hS hL RS RL h1' h2'
    have hm := (mem_movesBy.mp (pickOf_mem hS)).2
    simp only at hm
    have hrr := pickOf_real hS
    have hq : q = .prover ∨ (q ∈ S.parties ∧ q ≠ .prover) := by
      by_cases hqp : q = .prover
      · exact .inl hqp
      · right
        refine ⟨entryAt_mem S ppS xS device σS (turn := (Pl).turn) (r := ρS q) fun b hb => ?_, hqp⟩
        simp only [hqp, ite_false] at hm
        rw [hm, hb] at hrr; cases hrr
    have hvq : q ≠ .prover → ∀ run place rs bytes spec pg kp, mv = .send run place rs bytes spec pg kp →
        Uses S ppS xS spec := by
      intro hqp run place rs bytes spec pg kp hmv
      simp only [hqp, ite_false] at hm
      exact entryAt_spec S ppS xS device σS hqp (hm ▸ hmv)
    exact rel_next_same S ppS xS h hdisj q mv hq hkind hpq hvq RS RL e hRS hRL hwS hwL hes het hkS hkL c
  have abortL : ∀ q mv, pickOf (Pl).turn.first
      (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) =
        some (q, mv) → aborts mv = true → False := by
    intro q mv hL hab
    obtain ⟨R, hR⟩ := step_of_aborts (send := sendAt device σL (Pl).turn) (run := σL.run) hL hab
    rw [hR] at h2'; cases h2'
  cases hpk : (Pl).kind with
  | forward =>
    obtain ⟨hr, hin, hfb⟩ := kind_forward specs pp x k device P σL hpk
    have hmv : (TS).move = strip (Pl).turn.move := by simp [turnOf, hpk]
    have hfs : (TS).first = (Pl).turn.first := by simp [turnOf, hpk]
    have key : ∃ q mv, pickOf (TS).first
        (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) = some (q, mv) ∧
        pickOf (Pl).turn.first
          (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) =
          some (q, mv.under k) := by
      rw [hmv, hfs]
      by_cases hf : (Pl).turn.first = true
      · rw [hf]
        refine ⟨.prover, strip (Pl).turn.move,
          pickOf_prover (distinct_map _ _) (prover_mem_movesBy _ _ _) (by rw [real_strip]; exact hr), ?_⟩
        rw [under_strip k _ hin]
        exact pickOf_prover (distinct_map _ _) (prover_mem_movesBy _ _ _) hr
      · have hb := hfb.resolve_left hf
        have hl := lifts_all hk h.shared h.count h.kept h.arrival (Pl).turn hb ρL ρS hρL
          fun q hq n hn => (hρ1 q hq (early_false specs pp x k device hb q hq) n hn).symm
        obtain ⟨P1, _⟩ := pick_lifts k _ _ (strip (Pl).turn.move) (Pl).turn.move (Pl).turn.first (Pl).turn.first hl
          (.inl ⟨by rw [real_strip]; exact hr, (under_strip k _ hin).symm⟩) (by rw [real_strip])
        rcases hS : pickOf (Pl).turn.first
            (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (strip (Pl).turn.move))
          with _ | ⟨q, mv⟩
        · have := real_of_pickOf (distinct_map _ _) hS _ (prover_mem_movesBy _ _ _)
          simp only [real_strip] at this
          rw [hr] at this; cases this
        · rcases P1 q mv hS with hL | ⟨q', mv', hL, hab⟩
          · exact ⟨q, mv, rfl, hL⟩
          · exact (abortL q' mv' hL hab).elim
    obtain ⟨q, mv, hS, hL⟩ := key
    refine same q mv hS hL (by rw [hpk]; decide) fun hqp => ⟨hpk, ?_⟩
    subst hqp
    have hm := (mem_movesBy.mp (pickOf_mem hS)).2
    simp only [ite_true] at hm
    rw [hm, hmv, under_strip k _ hin]
  | low =>
    obtain ⟨hb, hm⟩ := kind_low specs pp x k device P σL hpk
    have hmv : (TS).move = .wait (some 0) [] := by simp [turnOf, hpk]
    have hfs : (TS).first = false := by simp [turnOf, hpk]
    have hl := lifts_all hk h.shared h.count h.kept h.arrival (Pl).turn hb ρL ρS hρL
      fun q hq n hn => (hρ1 q hq (early_false specs pp x k device hb q hq) n hn).symm
    have hmL : Lifts k (TS).move (Pl).turn.move := by
      rw [hmv]; exact .inr ⟨rfl, fun hr => .inl (high_of k _ (hm hr).1 (hm hr).2.2)⟩
    have hf : ((TS).first = true ∧ real (TS).move = true) ↔ ((Pl).turn.first = true ∧ real (Pl).turn.move = true) := by
      rw [hfs]
      exact ⟨fun h => absurd h.1 (by simp), fun ⟨h1, h2⟩ => absurd h1 (by rw [(hm h2).2.1]; simp)⟩
    obtain ⟨P1, _⟩ := pick_lifts k _ _ _ _ _ _ hl hmL hf
    rcases hS : pickOf (TS).first
        (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) with _ | ⟨q, mv⟩
    · obtain ⟨hlS, hwS, hkS⟩ := step_none hS h1'
      have hnr := real_of_pickOf (distinct_map _ _) hS
      have hnrq : ∀ q ∈ honest specs, real (entryAt S ppS xS device σS (Pl).turn (ρS q) q) = false := by
        intro q hq
        exact hnr (q, entryAt S ppS xS device σS (Pl).turn (ρS q) q)
          (mem_movesBy.mpr ⟨.inl hq, by simp only [hqh q hq, ↓reduceIte]⟩)
      have hpass : ∀ q ∈ honest specs,
          passes (entryK specs pp x k device q σL (Pl).turn hkl (fun _ => none)) = true := by
        intro q hq
        have hqp := hqh q hq
        by_cases hfl : ∃ n, entryAt S ppS xS device σS (Pl).turn (fun _ => none) q = .flip n
        · obtain ⟨n, hn⟩ := hfl
          have hqS := entryAt_mem S ppS xS device σS (fun b hb => by rw [hb] at hn; cases hn)
          have hn' : entryK specs pp x k device q σL (Pl).turn hkl (fun _ => none) = .flip n := by
            rw [hh q hqp]; exact hn
          have hr' : real (entryK specs pp x k device q σL (Pl).turn hkl (ρS q)) = true :=
            entryMoveOf_at_flip device q (Pl).turn.observed σL (ρS q) _ k n hn' (hρS q hqS hqp n hn)
          rw [hh q hqp, hnrq q hq] at hr'; cases hr'
        · push_neg at hfl
          by_contra hpf
          simp only [Bool.not_eq_true] at hpf
          have hfK : ∀ n, entryK specs pp x k device q σL (Pl).turn hkl (fun _ => none) ≠ .flip n := by
            intro n hn; rw [hh q hqp] at hn; exact hfl n hn
          have hre := real_of_not_passes hpf hfK
          have e1 : entryK specs pp x k device q σL (Pl).turn hkl (ρS q) =
              entryK specs pp x k device q σL (Pl).turn hkl (fun _ => none) :=
            entryMoveOf_at_rand device q (Pl).turn.observed σL (ρS q) _ k hfK
          rw [← e1, hh q hqp, hnrq q hq] at hre; cases hre
      have hW : ∀ q ∈ honest specs, listMove specs pp x device q σL (Pl).turn (ρL q) =
            partyMove specs pp x k device q σL (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q)
              (.wait none []) ∨
          (partyMove specs pp x k device q σL (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q)
              (.wait none []) = .wait (some 0) [] ∧
            (real (listMove specs pp x device q σL (Pl).turn (ρL q)) = true →
              aborts (listMove specs pp x device q σL (Pl).turn (ρL q)) = true)) := by
        intro q hq
        have hqp := hqh q hq
        have hρq : ρL q = randOf (Pl).need c (honest specs) 0 q :=
          hρ2 q hq (.inr fun n hn => passes_not_flip (hpass q hq) n (by rw [hh q hqp]; exact hn))
        have := party_wait specs pp x k device q hqp σL (Pl).turn hkl (ρL q) (hpass q hq)
          (fun hv b hb' => hnd b (by subst hv; rw [← hh _ (by decide)]; exact hb'))
        rw [hρq] at this ⊢
        exact this
      rcases step_aside_wait _ _ (Pl).turn.move (Pl).turn.first (sendAt device σL (Pl).turn) σL.run hW with
        he | ⟨R, hR, _⟩
      · rw [he] at h2'
        refine rel_next_out S ppS xS h hdisj RS RL c (.inr hlS) (.inr ⟨hlS, hwS, hkS⟩)
          (by rw [listStep_eq]; exact h2') (step_out (fun q mv hq => ?_) h2')
        exact outPick q mv (pickOf_mem hq) (pickOf_real hq) fun hqp => by
          subst hqp
          have := (mem_movesBy.mp (pickOf_mem hq)).2
          simp only [ite_true] at this
          rw [this]
          exact (hm (this ▸ pickOf_real hq)).1
      · rw [hR] at h2'; cases h2'
    · rcases P1 q mv hS with hL | ⟨q', mv', hL, hab⟩
      · refine same q mv hS hL (by rw [hpk]; decide) fun hqp => ?_
        subst hqp
        have := (mem_movesBy.mp (pickOf_mem hS)).2
        simp only [ite_true] at this
        have hrr := pickOf_real hS
        rw [this, hmv] at hrr; cases hrr
      · exact (abortL q' mv' hL hab).elim
  | junk =>
    obtain ⟨hnf, hbr⟩ := kind_junk specs pp x k device P σL hpk
    have hmv : (TS).move = junk := by simp [turnOf, hpk]
    have hfs : (TS).first = true := by simp [turnOf, hpk]
    have hS : pickOf (TS).first
        (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) =
          some (.prover, junk) := by
      rw [hmv, hfs]; exact pickOf_prover (distinct_map _ _) (prover_mem_movesBy _ _ _) rfl
    obtain ⟨e, hl, hes, her, hw, hkp⟩ := step_junk hS h1'
    have hq : ∀ q ∈ honest specs, listMove specs pp x device q σL (Pl).turn (ρL q) =
          partyMove specs pp x k device q σL (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q)
            (.wait none []) ∨
        (real (partyMove specs pp x k device q σL (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q)
            (.wait none [])) = false ∧
          (real (listMove specs pp x device q σL (Pl).turn (ρL q)) = true →
            High k (listMove specs pp x device q σL (Pl).turn (ρL q)) ∨
              aborts (listMove specs pp x device q σL (Pl).turn (ρL q)) = true)) ∨
        ((real (listMove specs pp x device q σL (Pl).turn (ρL q)) = true →
            inEntry k (listMove specs pp x device q σL (Pl).turn (ρL q)) = true) ∧
          (real (partyMove specs pp x k device q σL (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q)
              (.wait none [])) = true →
            High k (partyMove specs pp x k device q σL (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q)
              (.wait none [])))) := by
      intro q hq
      have hqp := hqh q hq
      cases hbq : belowOf specs pp x k device q σL (Pl).turn.observed with
      | true =>
        obtain ⟨e1, _, _⟩ := party_early specs pp x k device q hqp σL (Pl).turn hkl hbq (ρL q) (hrE q hq hbq)
        left
        rw [e1, hρ2 q hq (.inl hbq)]
      | false =>
        have hr : ∀ n, entryK specs pp x k device q σL (Pl).turn hkl (fun _ => none) = .flip n → (ρL q n).isSome := by
          intro n hn
          rw [hh q hqp] at hn
          have hqS := entryAt_mem S ppS xS device σS (fun b hb => by rw [hb] at hn; cases hn)
          rw [hρ1 q hq hbq n hn]
          exact hρS q hqS hqp n hn
        exact party_aside specs pp x k device q hqp σL (Pl).turn hkl hbq (ρL q) _ hr fun hpq =>
          hρ2 q hq (.inr fun n hn => passes_not_flip hpq n (by rw [hh q hqp]; exact hn))
    have hW' : ∀ q ∈ honest specs, real (partyMove specs pp x k device q σL (Pl).turn.observed
          (randOf (Pl).need c (honest specs) 0 q) (.wait none [])) = true →
        ∃ j b, j ≠ k ∧ real b = true ∧ partyMove specs pp x k device q σL (Pl).turn.observed
          (randOf (Pl).need c (honest specs) 0 q) (.wait none []) = b.under j :=
      fun q _ hr => partyMove_under specs pp x k device q σL _ _ hr
    have hj : (∃ q ∈ honest specs, listMove specs pp x device q σL (Pl).turn (ρL q) =
          partyMove specs pp x k device q σL (Pl).turn.observed (randOf (Pl).need c (honest specs) 0 q)
            (.wait none []) ∧
          real (listMove specs pp x device q σL (Pl).turn (ρL q)) = true ∧
          ∃ j rest, (listMove specs pp x device q σL (Pl).turn (ρL q)).position = j :: rest ∧ j < k) ∨
        (real (Pl).turn.move = true ∧ inEntry k (Pl).turn.move = false ∧
          ((Pl).turn.first = true ∨ beats k (Pl).turn.move = true)) := by
      cases he : early specs pp x k device σL (Pl).turn.observed with
      | true =>
        obtain ⟨q, hq, hbq⟩ := early_true specs pp x k device he
        obtain ⟨e1, e2, e3⟩ := party_early specs pp x k device q (hqh q hq) σL (Pl).turn hkl hbq (ρL q)
          (hrE q hq hbq)
        exact .inl ⟨q, hq, by rw [e1, hρ2 q hq (.inl hbq)], e2, e3⟩
      | false =>
        obtain ⟨hr, hfb⟩ := hbr.resolve_left (by simp [he])
        refine .inr ⟨hr, ?_, hfb⟩
        by_contra hc
        simp only [Bool.not_eq_false] at hc
        exact hnf ⟨hr, hc, .inr he⟩
    rcases pick_aside k (prover_not_honest specs) _ _ (Pl).turn.move (Pl).turn.first hq hW' hj
        (fun ⟨a, b, c⟩ => hnf ⟨a, b, .inl c⟩) with ⟨q, mv, hL, hWp, hin, _⟩ | ⟨q, mv, hL, hab⟩
    · rw [step_of_pick _ _ hL hWp] at h2'
      refine rel_next_out S ppS xS h hdisj RS RL c (.inl hpk) (.inl ⟨e, hl, hes, her, hw, hkp⟩)
        (by rw [listStep_eq]; exact h2') (step_out (fun q' mv' hq' => ?_) h2')
      rw [hWp] at hq'
      obtain ⟨e1, e2⟩ := Prod.mk.inj (Option.some.inj hq')
      rw [← e1, ← e2]
      exact outPick q mv (pickOf_mem hWp) (pickOf_real hWp) fun _ => hin
    · exact (abortL q mv hL hab).elim

/-- **The step where the entry's run ends while the list's goes on**: the move is the entry verifier's bit of the
entry's run, which the list pushes inside entry `k`. -/
theorem one_end (RS RL : Run)
    (h1 : step (sendAt device σS TS) (TS).first
      (S.parties.map fun q => (q, moveAt (fun q g => build S ppS q xS g) device σS TS (ρS q) q)) σS.run = .inl RS)
    (h2 : step (sendAt device σL (Pl).turn) (Pl).turn.first
      ((Spec.list specs).parties.map fun q =>
        (q, moveAt (fun q g => build (Spec.list specs) pp q x g) device σL (Pl).turn (ρL q) q)) σL.run = .inr RL) :
    ∃ place result, entryAt S ppS xS device σS (Pl).turn (ρS .verifier) .verifier = .output [] place result ∧
      RS.bit = result.isOk ∧
      RS.log = σS.run.log.push ⟨[], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
        σS.run.log.size + σS.run.waits⟩ ∧
      RL.log = σL.run.log.push ⟨[k], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
        σS.run.log.size + σS.run.waits⟩ := by
  have hsend : ∀ q spec pg bytes, sendAt device σS TS q spec pg bytes = sendAt device σL (Pl).turn q spec pg bytes :=
    fun q spec pg bytes => by rw [sendAt_turnOf specs device σS σL _ h.count]
  have h1' : step (sendAt device σS TS) (TS).first
      (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) σS.run = .inl RS := by
    rw [step_entry hP hSH] at h1
    rw [← h1]
    congr 1
    exact movesBy_congr _ fun q _ hqp =>
      entryAt_turn S ppS xS device σS (turn := (Pl).turn) (turn' := TS) rfl (ρS q) hqp
  have h2' : step (sendAt device σL (Pl).turn) (Pl).turn.first
      (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) σL.run =
        .inr RL := by
    rw [list_step specs hLP] at h2
    exact h2
  have same : ∀ q mv,
      pickOf (TS).first (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) =
        some (q, mv) →
      pickOf (Pl).turn.first
          (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) =
        some (q, mv.under k) →
      ∃ place result, entryAt S ppS xS device σS (Pl).turn (ρS .verifier) .verifier = .output [] place result ∧
        RS.bit = result.isOk ∧
        RS.log = σS.run.log.push ⟨[], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          σS.run.log.size + σS.run.waits⟩ ∧
        RL.log = σL.run.log.push ⟨[k], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          σS.run.log.size + σS.run.waits⟩ := by
    intro q mv hS hL
    rcases same_inl (hsend q) h.count hS hL RS h1' with ⟨RL', hRL'⟩ | ⟨RL', place, result, hRL', hqv, hmv, hb, hlS, hlL⟩
    · rw [hRL'] at h2'; cases h2'
    · rw [hRL'] at h2'
      cases h2'
      subst hqv
      have hm := (mem_movesBy.mp (pickOf_mem hS)).2
      simp only [reduceCtorEq, ite_false] at hm
      exact ⟨place, result, hm.symm.trans hmv, hb, hlS, hlL⟩
  have abortL : ∀ q mv, pickOf (Pl).turn.first
      (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) =
        some (q, mv) → aborts mv = true → False := by
    intro q mv hL hab
    obtain ⟨R, hR⟩ := step_of_aborts (send := sendAt device σL (Pl).turn) (run := σL.run) hL hab
    rw [hR] at h2'; cases h2'
  cases hpk : (Pl).kind with
  | forward =>
    obtain ⟨hr, hin, hfb⟩ := kind_forward specs pp x k device P σL hpk
    have hmv : (TS).move = strip (Pl).turn.move := by simp [turnOf, hpk]
    have hfs : (TS).first = (Pl).turn.first := by simp [turnOf, hpk]
    have key : ∃ q mv, pickOf (TS).first
        (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) = some (q, mv) ∧
        pickOf (Pl).turn.first
          (movesBy (honest specs) (fun q => listMove specs pp x device q σL (Pl).turn (ρL q)) (Pl).turn.move) =
          some (q, mv.under k) := by
      rw [hmv, hfs]
      by_cases hf : (Pl).turn.first = true
      · rw [hf]
        refine ⟨.prover, strip (Pl).turn.move,
          pickOf_prover (distinct_map _ _) (prover_mem_movesBy _ _ _) (by rw [real_strip]; exact hr), ?_⟩
        rw [under_strip k _ hin]
        exact pickOf_prover (distinct_map _ _) (prover_mem_movesBy _ _ _) hr
      · have hb := hfb.resolve_left hf
        have hl := lifts_all hk h.shared h.count h.kept h.arrival (Pl).turn hb ρL ρS hρL
          fun q hq n hn => (hρ1 q hq (early_false specs pp x k device hb q hq) n hn).symm
        obtain ⟨P1, _⟩ := pick_lifts k _ _ (strip (Pl).turn.move) (Pl).turn.move (Pl).turn.first (Pl).turn.first hl
          (.inl ⟨by rw [real_strip]; exact hr, (under_strip k _ hin).symm⟩) (by rw [real_strip])
        rcases hS : pickOf (Pl).turn.first
            (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (strip (Pl).turn.move))
          with _ | ⟨q, mv⟩
        · have := real_of_pickOf (distinct_map _ _) hS _ (prover_mem_movesBy _ _ _)
          simp only [real_strip] at this
          rw [hr] at this; cases this
        · rcases P1 q mv hS with hL | ⟨q', mv', hL, hab⟩
          · exact ⟨q, mv, rfl, hL⟩
          · exact (abortL q' mv' hL hab).elim
    obtain ⟨q, mv, hS, hL⟩ := key
    exact same q mv hS hL
  | low =>
    obtain ⟨hb, hm⟩ := kind_low specs pp x k device P σL hpk
    have hmv : (TS).move = .wait (some 0) [] := by simp [turnOf, hpk]
    have hfs : (TS).first = false := by simp [turnOf, hpk]
    have hl := lifts_all hk h.shared h.count h.kept h.arrival (Pl).turn hb ρL ρS hρL
      fun q hq n hn => (hρ1 q hq (early_false specs pp x k device hb q hq) n hn).symm
    have hmL : Lifts k (TS).move (Pl).turn.move := by
      rw [hmv]; exact .inr ⟨rfl, fun hr => .inl (high_of k _ (hm hr).1 (hm hr).2.2)⟩
    have hf : ((TS).first = true ∧ real (TS).move = true) ↔ ((Pl).turn.first = true ∧ real (Pl).turn.move = true) := by
      rw [hfs]
      exact ⟨fun h => absurd h.1 (by simp), fun ⟨h1, h2⟩ => absurd h1 (by rw [(hm h2).2.1]; simp)⟩
    obtain ⟨P1, _⟩ := pick_lifts k _ _ _ _ _ _ hl hmL hf
    rcases hS : pickOf (TS).first
        (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) with _ | ⟨q, mv⟩
    · have hw : waiting (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q)
          (TS).move) = true := by
        rw [hmv]; simp [waiting, movesBy, List.any_append]
      obtain ⟨R, hR⟩ := step_wait_inr (send := sendAt device σS TS) (run := σS.run) hS hw
      rw [hR] at h1'; cases h1'
    · rcases P1 q mv hS with hL | ⟨q', mv', hL, hab⟩
      · exact same q mv hS hL
      · exact (abortL q' mv' hL hab).elim
  | junk =>
    have hmv : (TS).move = junk := by simp [turnOf, hpk]
    have hfs : (TS).first = true := by simp [turnOf, hpk]
    have hS : pickOf (TS).first
        (movesBy (honest specs) (fun q => entryAt S ppS xS device σS (Pl).turn (ρS q) q) (TS).move) =
          some (.prover, junk) := by
      rw [hmv, hfs]; exact pickOf_prover (distinct_map _ _) (prover_mem_movesBy _ _ _) rfl
    obtain ⟨R, hR⟩ := step_junk_inr (run := σS.run) hS (send := sendAt device σS TS) rfl
    rw [hR] at h1'; cases h1'

end OneStep

end Core.Spec.ListWith
