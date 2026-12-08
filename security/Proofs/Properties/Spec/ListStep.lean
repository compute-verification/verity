module

public import Proofs.Properties.Spec.ListSound
public import Proofs.Properties.Spec.Walk

/-!
# A list's soundness from an entry's: the loop's facts the simulation reads

The list verifier's move is the first entry's move that its walk does not go on past (`walk_runs_last`), and entry
`k`'s move in the list is the entry verifier's own where the two runs are related (`entry_move`): what it holds of
entry `k` is what it holds of the entry's run (`holdsAt_entry`), and its walk reads its device's store only under the
ids its order names (`walk_kept`). A move the walk goes on past is the same whatever randomness its device gives
(`walk_randomness`).
-/

@[expose] public section

open Core Properties.Spec.Loop

namespace Core.Spec.ListSim

theorem entryMove_outside (E : (S : Spec) × S.Params × S.Statement) {j a : Nat} (h : a ≠ j) (M : Log) (d : Device) :
    entryMove E j (M.outside a) d = entryMove E j M d := by
  simp only [entryMove, Log.inside_outside h]

theorem ahead_cons (j : Nat) (m : Move) (ms : List (Nat × Move)) :
    ahead ((j, m) :: ms) = if passes m then ahead ms else some (m.under j) := by
  unfold ahead firstAt
  cases h : passes m <;> simp [h]

/-- **The list verifier's move**: the first entry's move its walk does not go on past, and else, where an entry
waits, a wait. -/
theorem walk_runs_last (d : Device) (check : View Unit → Flock.V Unit) :
    ∀ (specs : List Spec) (pps : Specs.Params specs) (xs : Specs.Statement specs) {W : Type}
      (input : W → Specs.Input specs) (sid : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits),
    let r := (Specs.runs specs pps xs input (.last check)).walk .verifier d sid parties () M h w
    let ms := ((entries specs pps xs).zipIdx h.size).map fun (E, j) => (j, entryMove E j M d)
    (∀ m, ahead ms = some m → r = m) ∧
      (ahead ms = none → (w.isSome ∨ ms.any (fun (_, m) => m matches .wait _ _)) → ∃ wake senders, r = .wait wake senders) ∧
      (ahead ms = none → real r = true → ∃ place result, r = .output [] place result)
  | [], _, _, _, _, sid, parties, M, h, w => by
    simp only [Specs.runs, entries, List.zipIdx_nil, List.map_nil, ahead, firstAt, List.find?_nil, Option.map_none,
      reduceCtorEq, false_implies, implies_true, List.any_nil, Bool.false_eq_true, or_false, true_and]
    refine ⟨fun _ hw => ?_, fun _ hre => ?_⟩
    · rw [walk_last]
      rcases w with _ | ⟨wake, senders⟩
      · simp at hw
      · exact ⟨wake, senders, rfl⟩
    · rw [walk_last] at hre ⊢
      rcases w with _ | ⟨wake, senders⟩
      · simp only [lastMove_verifier] at hre ⊢
        split
        · rename_i hf; rw [hf] at hre; cases hre
        · exact ⟨_, _, rfl⟩
      · cases hre
  | S :: rest, (pp, pps), (x, xs), _, input, sid, parties, M, h, w => by
    intro r ms
    have hr : r = (Order.run S.id (fun w _ => (input w).1) S.parties (S.order pp x)
        (Specs.runs rest pps xs (fun w => (input w).2) (.last check))).walk .verifier d sid parties () M h w := rfl
    rw [walk_run] at hr
    have hms : ms = (h.size, entryMove ⟨S, pp, x⟩ h.size M d) ::
        ((entries rest pps xs).zipIdx (h.size + 1)).map fun (E, j) => (j, entryMove E j (M.outside h.size) d) := by
      simp only [ms, entries, List.zipIdx_cons, List.map_cons, List.cons.injEq, true_and]
      refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
      have : h.size + 1 ≤ j := (List.mem_zipIdx hE).1
      simp only [entryMove_outside E (show h.size ≠ j by omega)]
    have hin : entryMove ⟨S, pp, x⟩ h.size M d = innerOf d S.id S.parties (S.order pp x) (M.inside h.size) := rfl
    rw [hms]
    rw [← hin] at hr
    generalize entryMove ⟨S, pp, x⟩ h.size M d = mv at hr
    rcases mv with _ | _ | _ | _ | ⟨wake, senders⟩ | bit
    rotate_left 4
    · have ih := walk_runs_last d check rest pps xs (fun w => (input w).2) sid parties (M.outside h.size)
        (h.push none) (some (Waits.and wake senders w))
      simp only [Array.size_push] at ih
      rw [ahead_cons]
      simp only [passes, ite_true]
      refine ⟨fun m hm => hr.trans (ih.1 m hm), fun hn _ => ?_, fun hn hre => ?_⟩
      · obtain ⟨wake', senders', h'⟩ := ih.2.1 hn (.inl rfl)
        exact ⟨wake', senders', hr.trans h'⟩
      · rw [hr] at hre ⊢; exact ih.2.2 hn hre
    · have ih := walk_runs_last d check rest pps xs (fun w => (input w).2) sid parties (M.outside h.size)
        (h.push bit) w
      simp only [Array.size_push] at ih
      rw [ahead_cons]
      simp only [passes, ite_true]
      refine ⟨fun m hm => hr.trans (ih.1 m hm), fun hn hw => ?_, fun hn hre => ?_⟩
      · obtain ⟨wake', senders', h'⟩ := ih.2.1 hn (by simpa [List.any_cons] using hw)
        exact ⟨wake', senders', hr.trans h'⟩
      · rw [hr] at hre ⊢; exact ih.2.2 hn hre
    all_goals
      rw [ahead_cons]
      simp only [passes, Bool.false_eq_true, ite_false, Option.some.injEq, reduceCtorEq, false_implies, and_true]
      exact fun m hm => hm ▸ hr

theorem step_kept {W : Type} (m : Message W) (d : Device) (kept : String → Option ByteArray) (id : String)
    (parties : List Party) (M : Log) (h : Held) (hk : kept id = d.kept id) :
    m.step .verifier { d with kept } id parties () M h = m.step .verifier d id parties () M h := by
  unfold Message.step
  simp only [hk]

/-- The walk reads its device's store only under the ids its order names. -/
theorem walk_kept (d : Device) (kept : String → Option ByteArray) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits),
    (∀ i, i = id ∨ Names i O → kept i = d.kept i) →
    O.walk .verifier { d with kept } id parties () M h w = O.walk .verifier d id parties () M h w := by
  induction O with
  | round m next ih =>
    intro id parties M h w hk
    rw [walk_round, walk_round, step_kept m d kept id parties M h (hk id (.inl rfl))]
    split
    · exact ih none id parties M _ w fun i hi => hk i (hi.imp_right (Names.round m next none))
    · rcases w with _ | ⟨wake, senders⟩
      · simp only
        split
        · rfl
        · rename_i r L' h' _
          exact ih r id parties L' h' none fun i hi => hk i (hi.imp_right (Names.round m next r))
      · rfl
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties M h w hk
    rw [walk_run, walk_run]
    have hin : innerOf { d with kept } rid rparties inner (M.inside h.size) =
        innerOf d rid rparties inner (M.inside h.size) := by
      unfold innerOf
      split
      · exact ihInner rid rparties _ #[] none fun i hi => hk i (.inr (by
          rcases hi with rfl | hi
          · exact Names.here input rparties inner next
          · exact Names.inner rid input rparties inner next hi))
      · rfl
    rw [hin]
    have hn : ∀ M' h' w', next.walk .verifier { d with kept } id parties () M' h' w' =
        next.walk .verifier d id parties () M' h' w' := fun M' h' w' =>
      ihNext id parties M' h' w' fun i hi => hk i (hi.imp_right (Names.next rid input rparties inner next))
    split <;> simp only [hn]
  | last check =>
    intro id parties M h w hk
    rw [walk_last, walk_last]
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier, hk id (.inl rfl)]
    · rfl

theorem of_inside (L : Log) (k : Nat) (p : Party) : (L.of p).inside k = (L.inside k).of p := by
  apply Array.ext'
  simp only [Log.of, Log.inside, Array.toList_filter, Array.toList_filterMap]
  induction L.toList with
  | nil => rfl
  | cons e l ih =>
    rcases e with ⟨_ | ⟨j, run⟩, place, sender, receivers, bytes, time⟩
    · by_cases h : (sender == p || receivers.contains p) = true <;> simp_all
    · by_cases h : (sender == p || receivers.contains p) = true <;> by_cases hj : j = k <;>
        simp_all

theorem shared_of (L : Log) (p : Party) (hp : p ≠ .prover) : (shared L).of p = L.of p := by
  simp only [shared, Log.of, Array.filter_filter]
  congr 1
  funext e
  by_cases hs : e.sender = p
  · subst hs; simp [hp]
  · by_cases hr : e.receivers.contains p = true
    · have : e.receivers.any (· != .prover) = true := List.any_eq_true.mpr ⟨p, by simpa using hr, by simpa using hp⟩
      simp [this]
    · have h1 : (e.sender == p) = false := by simpa using hs
      simp only [h1, Bool.false_or, Bool.not_eq_true] at hr ⊢
      simp only [hr, Bool.false_and]

theorem inside_map (L : Log) (k : Nat) (f : Entry → Nat) :
    Log.inside (L.map fun e => { e with time := f e }) k =
      (L.inside k).map fun e => { e with time := f { e with run := k :: e.run } } := by
  apply Array.ext'
  simp only [Log.inside, Array.toList_filterMap, Array.toList_map]
  induction L.toList with
  | nil => rfl
  | cons e l ih =>
    rcases e with ⟨_ | ⟨j, run⟩, place, sender, receivers, bytes, time⟩
    · simp_all
    · by_cases hj : j = k
      · subst hj; simp_all
      · simp_all

theorem holdsAt_entry (device : Party → Nat → Device) (σL σS : State) (k : Nat)
    (hsh : shared σS.run.log = shared (σL.run.log.inside k)) (har : ∀ t, σS.arrival t .verifier = σL.arrival t .verifier) :
    holdsAt device σS .verifier = (holdsAt device σL .verifier).inside k := by
  unfold holdsAt
  have hof : σS.run.log.of .verifier = (σL.run.log.inside k).of .verifier := by
    rw [← shared_of _ _ (by decide), hsh, shared_of _ _ (by decide)]
  rw [inside_map, of_inside, hof]
  congr 1
  funext e
  simp [har]
/-- **Entry `k`'s move in the list is the entry verifier's**, where the entry's run is entry `k`'s of the list's to
the verifier, their counts are equal and the verifier's device stores the same under each id the entry uses. -/
theorem entry_move (device : Party → Nat → Device) (S : Spec) (ppS : S.Params) (xS : S.Statement) (k : Nat)
    (σL σS : State) (hsh : shared σS.run.log = shared (σL.run.log.inside k))
    (har : ∀ t, σS.arrival t .verifier = σL.arrival t .verifier)
    (hcount : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits)
    (hkept : ∀ id, Uses S ppS xS id → lookup σS.run.kept .verifier id = lookup σL.run.kept .verifier id)
    (r : Nat → Option ByteArray) (turn : Turn) :
    entryMove ⟨S, ppS, xS⟩ k (holdsAt device σL .verifier) (deviceAt device σL .verifier r) =
      if S.parties.contains .verifier then moveAt (fun p g => build S ppS p xS g) device σS turn r .verifier
      else .done none := by
  unfold entryMove
  split
  · simp only [moveAt, build]
    rw [holdsAt_entry device σL σS k hsh har]
    have hd : deviceAt device σS .verifier r = { deviceAt device σL .verifier r with
        kept := fun id => (lookup σS.run.kept .verifier id).or ((device .verifier (σL.run.log.size + σL.run.waits)).kept id) } := by
      simp only [deviceAt, hcount, lookup]
    rw [hd]
    refine (walk_kept _ _ _ _ _ _ _ _ fun i hi => ?_).symm
    have hu : Uses S ppS xS i := hi
    simp only [deviceAt]
    rw [hkept i hu]
    rfl
  · rfl

theorem real_under (m : Move) (k : Nat) : real (m.under k) = real m := by
  cases m <;> rfl

/-- A message the walk sends is of its spec or of one its order names. -/
theorem walk_spec (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (run : Path) (place : Nat)
      (rs : List Party) (bytes : ByteArray) (spec : String) (pg : Option String) (kp : Bool),
    O.walk .verifier d id parties () M h w = .send run place rs bytes spec pg kp → spec = id ∨ Names spec O := by
  induction O with
  | round m next ih =>
    intro id parties M h w run place rs bytes spec pg kp hw
    rw [walk_round] at hw
    split at hw
    · exact (ih none id parties M _ w run place rs bytes spec pg kp hw).imp_right (Names.round m next none)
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
          exact (ih r' id parties L' h' none run place rs bytes spec pg kp hw).imp_right (Names.round m next r')
      · cases hw
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties M h w run place rs bytes spec pg kp hw
    rw [walk_run] at hw
    unfold innerOf at hw
    by_cases hc : rparties.contains .verifier = true
    · simp only [hc, ite_true] at hw
      generalize hx : inner.walk .verifier d rid rparties () (M.inside h.size) #[] none = x at hw
      rcases x with ⟨run', place', rs', bytes', spec', pg', kp'⟩ | _ | _ | _ | _ | _
      · simp only [Move.under, Move.send.injEq] at hw
        obtain ⟨-, -, -, -, rfl, -, -⟩ := hw
        rcases ihInner rid rparties _ #[] none run' place' rs' bytes' spec' pg' kp' hx with rfl | hn
        · exact .inr (Names.here input rparties inner next)
        · exact .inr (Names.inner rid input rparties inner next hn)
      all_goals first
        | (simp [Move.under] at hw; done)
        | exact (ihNext id parties _ _ _ run place rs bytes spec pg kp hw).imp_right (Names.next rid input rparties inner next)
    · simp only [hc, Bool.false_eq_true, ite_false] at hw
      exact (ihNext id parties _ _ _ run place rs bytes spec pg kp hw).imp_right (Names.next rid input rparties inner next)
  | last check =>
    intro id parties M h w run place rs bytes spec pg kp hw
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier] at hw
      split at hw <;> cases hw
    · cases hw

section LV

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

theorem list_move (S : Spec) (ppS : S.Params) (xS : S.Statement) (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩)
    (hv : S.parties.contains .verifier = true) (σL σS : State)
    (hsh : shared σS.run.log = shared (σL.run.log.inside k))
    (har : ∀ t, σS.arrival t .verifier = σL.arrival t .verifier)
    (hcount : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits)
    (hkept : ∀ id, Uses S ppS xS id → lookup σS.run.kept .verifier id = lookup σL.run.kept .verifier id)
    (ρ : Nat → Option ByteArray) (turnL turnS : Turn) :
    let mL := moveAt (fun p g => build (Spec.list specs) pp p x g) device σL turnL ρ .verifier
    let mS := moveAt (fun p g => build S ppS p xS g) device σS turnS ρ .verifier
    (∀ m', ahead (movesWith specs pp x k device σL ρ mS) = some m' → mL = m') ∧
      (ahead (movesWith specs pp x k device σL ρ mS) = none → (∃ w s, mS = .wait w s) → ∃ w s, mL = .wait w s) ∧
      (ahead (movesWith specs pp x k device σL ρ mS) = none → real mL = true → ∃ place result, mL = .output [] place result) := by
  intro mL mS
  have hms : ((entries specs pp x).zipIdx (0 : Nat)).map (fun (E, j) =>
      (j, entryMove E j (holdsAt device σL .verifier) (deviceAt device σL .verifier ρ))) =
      movesWith specs pp x k device σL ρ mS := by
    refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
    by_cases hj : j = k
    · subst hj
      have hE' := (List.mem_zipIdx hE)
      have : E = ⟨S, ppS, xS⟩ := by
        have h3 := hE'.2.2
        simp only [Nat.sub_zero] at h3
        rw [h3]
        have hl : j < (entries specs pp x).length := by have := hE'.2.1; omega
        rw [List.getElem?_eq_getElem hl] at hk
        exact Option.some.inj hk
      subst this
      simp only [ite_true, entry_move device S ppS xS j σL σS hsh har hcount hkept ρ turnS, hv, mS]
    · simp only [hj, ite_false]
  have h := walk_runs_last (deviceAt device σL .verifier ρ) (fun view => if view.held.accepts then pure () else throw LIST)
    specs pp x (fun input => input) (Spec.list specs).id (Spec.list specs).parties (holdsAt device σL .verifier) #[] none
  simp only [Array.size_empty, hms] at h
  refine ⟨fun m' hm' => h.1 m' hm', fun hn hw => h.2.1 hn (.inr ?_), fun hn hre => h.2.2 hn hre⟩
  obtain ⟨w, s, hws⟩ := hw
  rw [List.any_eq_true]
  have hkl : k < (entries specs pp x).length := by
    by_contra hc
    rw [List.getElem?_eq_none (by omega)] at hk
    cases hk
  refine ⟨(k, mS), List.mem_map.mpr ⟨((entries specs pp x)[k], k), List.mem_zipIdx_iff_getElem?.mpr ?_, by simp⟩, ?_⟩
  · simp
  · simp [hws]

end LV

end Core.Spec.ListSim
