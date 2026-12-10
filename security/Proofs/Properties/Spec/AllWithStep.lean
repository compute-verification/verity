module

public import Proofs.Properties.Spec.AllWith

/-!
# A list's soundness from an entry's where entries have attesters: the loop's facts

The walk of any party but the prover over a list (`runs_walk`): its move is the first entry's move that it does not go
on past (`innerAt`), and else a wait, an abort or, for the verifier, the list's bit. What a party besides the prover is
given in an entry is what it is given in the list (`readsAt`): nothing for the verifier, what an attester observes.
-/

@[expose] public section

namespace Core.Spec.AllWith

open Verity AllSim Properties.Spec.Loop

/-- What party `q` is given in an entry, from what it is given in the list. -/
def readsAt {W W' : Type} : (q : Party) → q ≠ .prover → q.Reads W → q.Reads W'
  | .verifier, _, _ => ()
  | .attester _, _, g => g
  | .prover, h, _ => absurd rfl h

theorem reads_map {W W' : Type} (f : W → W') (q : Party) (hq : q ≠ .prover) (g : q.Reads W) :
    Party.Reads.map f q g = readsAt q hq g := by
  cases q
  · exact absurd rfl hq
  · rfl
  · rfl

/-- The move of party `q`'s walk in the entry `E` at place `j`, on the log `M`, where `q` is given `g` in the list. -/
def innerAt (q : Party) (hq : q ≠ .prover) {W : Type} (g : q.Reads W) (E : (S : Spec) × S.Params × S.Statement)
    (j : Nat) (M : Log) (d : Capabilities) : Move :=
  if E.1.parties.contains q then
    (E.1.order E.2.1 E.2.2).walk q d E.1.id E.1.parties (readsAt q hq g) (M.inside j) #[] none
  else .done none

theorem innerAt_outside (q : Party) (hq : q ≠ .prover) {W : Type} (g : q.Reads W)
    (E : (S : Spec) × S.Params × S.Statement) {j a : Nat} (h : a ≠ j) (M : Log) (d : Capabilities) :
    innerAt q hq g E j (M.outside a) d = innerAt q hq g E j M d := by
  simp only [innerAt, Log.inside_outside h]

theorem walk_run_of (q : Party) (d : Capabilities) {W W' : Type} (rid : String) (input : W → Held → W')
    (rparties : List Party) (inner : Order W') (next : Order W) (id : String) (parties : List Party) (g : q.Reads W)
    (M : Log) (h : Held) (w : Option Waits) :
    (Order.run rid input rparties inner next).walk q d id parties g M h w =
      match (if rparties.contains q then
          inner.walk q d rid rparties (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none
        else .done none) with
      | .done bit => next.walk q d id parties g (M.outside h.size) (h.push bit) w
      | .wait wake senders => next.walk q d id parties g (M.outside h.size) (h.push none)
          (some (Waits.and wake senders w))
      | move => move.under h.size :=
  Order.walk.eq_3 (W := W) q d id parties g M h w W' rid input rparties inner next

theorem walk_last_of (q : Party) (d : Capabilities) {W : Type} (check : View Unit → Flock.V Unit) (id : String)
    (parties : List Party) (g : q.Reads W) (M : Log) (h : Held) (w : Option Waits) :
    (Order.last check : Order W).walk q d id parties g M h w =
      match w with
      | some (wake, senders) => .wait wake senders
      | none => lastMove q d id check M h := by
  rcases w with _ | ⟨wake, senders⟩
  · exact Order.walk.eq_5 (W := W) q d id parties g M h none check (by simp)
  · exact Order.walk.eq_4 (W := W) q d id parties g M h check wake senders

theorem walk_round_of (q : Party) (d : Capabilities) {W : Type} (m : Message W) (next : Option ByteArray → Order W)
    (id : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held) (w : Option Waits) :
    (Order.round m next).walk q d id parties g M h w =
      if !m.holds q then (next none).walk q d id parties g M (h.push none) w
      else match w with
        | some (wake, senders) => .wait wake senders
        | none =>
          match m.step q d id parties g M h with
          | .move move => move
          | .on read log held => (next read).walk q d id parties g log held none := by
  rcases w with _ | ⟨wake, senders⟩
  · exact Order.walk.eq_2 (W := W) q d id parties g M h none m next (by simp)
  · exact Order.walk.eq_1 (W := W) q d id parties g M h m next wake senders

theorem step_kept_of {W : Type} (q : Party) (m : Message W) (d : Capabilities) (kept : String → Option ByteArray)
    (id : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held) (hk : kept id = d.kept id) :
    m.step q { d with kept } id parties g M h = m.step q d id parties g M h := by
  unfold Message.step
  simp only [hk]

/-- Any party's walk reads its device's store only under the ids its order names. -/
theorem walk_kept_of (q : Party) (d : Capabilities) (kept : String → Option ByteArray) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held) (w : Option Waits),
    (∀ i, i = id ∨ Names i O → kept i = d.kept i) →
    O.walk q { d with kept } id parties g M h w = O.walk q d id parties g M h w := by
  induction O with
  | round m next ih =>
    intro id parties g M h w hk
    rw [walk_round_of, walk_round_of, step_kept_of q m d kept id parties g M h (hk id (.inl rfl))]
    split
    · exact ih none id parties g M _ w fun i hi => hk i (hi.imp_right (Names.round m next none))
    · rcases w with _ | ⟨wake, senders⟩
      · simp only
        split
        · rfl
        · rename_i r L' h' _
          exact ih r id parties g L' h' none fun i hi => hk i (hi.imp_right (Names.round m next r))
      · rfl
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties g M h w hk
    rw [walk_run_of, walk_run_of]
    have hin : (if rparties.contains q then
          inner.walk q { d with kept } rid rparties (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none
        else .done none) = (if rparties.contains q then
          inner.walk q d rid rparties (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none
        else .done none) := by
      split
      · exact ihInner rid rparties _ _ #[] none fun i hi => hk i (.inr (by
          rcases hi with rfl | hi
          · exact Names.here input rparties inner next
          · exact Names.inner rid input rparties inner next hi))
      · rfl
    rw [hin]
    have hn : ∀ M' h' w', next.walk q { d with kept } id parties g M' h' w' = next.walk q d id parties g M' h' w' :=
      fun M' h' w' => ihNext id parties g M' h' w' fun i hi => hk i (hi.imp_right (Names.next rid input rparties inner next))
    split <;> simp only [hn]
  | last check =>
    intro id parties g M h w hk
    rw [walk_last_of, walk_last_of]
    rcases w with _ | ⟨wake, senders⟩
    · unfold lastMove
      simp only [hk id (.inl rfl)]
    · rfl

theorem step_rand_of {W : Type} (q : Party) (m : Message W) (d : Capabilities) (r : Nat → Option ByteArray) (id : String)
    (parties : List Party) (g : q.Reads W) (M : Log) (h : Held)
    (hs : ∀ n, m.step q { d with randomness := fun _ => none } id parties g M h ≠ .move (.flip n)) :
    m.step q { d with randomness := r } id parties g M h = m.step q { d with randomness := fun _ => none } id parties g M h := by
  unfold Message.step at hs ⊢
  cases hM : M.message h.size with
  | some e => simp only [hM]
  | none =>
    simp only [hM] at hs ⊢
    by_cases hp : m.sender = q
    · simp only [hp, dite_true] at hs ⊢
      split
      · rfl
      · rename_i hst
        simp only [hst] at hs ⊢
        by_cases h0 : (m.randomness == 0) = true
        · simp only [h0, ite_true]
        · simp [h0] at hs
    · simp only [hp, dite_false]

/-- Any party's move with no randomness that is not a flip is its move with any. -/
theorem walk_rand_of (q : Party) (d : Capabilities) (r : Nat → Option ByteArray) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held) (w : Option Waits),
    (∀ n, O.walk q { d with randomness := fun _ => none } id parties g M h w ≠ .flip n) →
    O.walk q { d with randomness := r } id parties g M h w =
      O.walk q { d with randomness := fun _ => none } id parties g M h w := by
  induction O with
  | round m next ih =>
    intro id parties g M h w hw
    rw [walk_round_of] at hw
    rw [walk_round_of, walk_round_of]
    split
    · rename_i hh
      simp only [hh, ite_true] at hw
      exact ih none id parties g M _ w hw
    · rename_i hh
      simp only [hh] at hw
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        have hs : ∀ n, m.step q { d with randomness := fun _ => none } id parties g M h ≠ .move (.flip n) := by
          intro n hn
          rw [hn] at hw
          exact hw n rfl
        rw [step_rand_of q m d r id parties g M h hs]
        split
        · rfl
        · rename_i r' L' h' hs'
          rw [hs'] at hw
          exact ih r' id parties g L' h' none hw
      · rfl
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties g M h w hw
    rw [walk_run_of] at hw
    rw [walk_run_of, walk_run_of]
    have hin : (∀ n, (if rparties.contains q then inner.walk q { d with randomness := fun _ => none } rid rparties
          (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none else .done none) ≠ .flip n) →
        (if rparties.contains q then inner.walk q { d with randomness := r } rid rparties
          (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none else .done none) =
        (if rparties.contains q then inner.walk q { d with randomness := fun _ => none } rid rparties
          (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none else .done none) := by
      split
      · exact ihInner rid rparties _ _ #[] none
      · intro; rfl
    generalize hx : (if rparties.contains q then inner.walk q { d with randomness := fun _ => none } rid rparties
      (Party.Reads.map (input · h) q g) (M.inside h.size) #[] none else Move.done none) = x at hw hin
    rcases x with _ | _ | _ | n | _ | _
    · rw [hin (by simp)]
    · rw [hin (by simp)]
    · rw [hin (by simp)]
    · exact absurd rfl (hw n)
    · rw [hin (by simp)]; exact ihNext id parties g _ _ _ hw
    · rw [hin (by simp)]; exact ihNext id parties g _ _ _ hw
  | last check =>
    intro id parties g M h w hw
    rw [walk_last_of, walk_last_of]
    rcases w with _ | ⟨wake, senders⟩
    · unfold lastMove; rfl
    · rfl

/-- Where any party's move with no randomness flips `n` bytes, it makes a message, a bit or an abort once its device
has them. -/
theorem walk_flip_of (q : Party) (d : Capabilities) (r : Nat → Option ByteArray) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held) (w : Option Waits) (n : Nat),
    O.walk q { d with randomness := fun _ => none } id parties g M h w = .flip n → (r n).isSome →
    real (O.walk q { d with randomness := r } id parties g M h w) = true := by
  induction O with
  | round m next ih =>
    intro id parties g M h w n hw hr
    rw [walk_round_of] at hw
    rw [walk_round_of]
    split
    · rename_i hh
      simp only [hh, ite_true] at hw
      exact ih none id parties g M _ w n hw hr
    · rename_i hh
      simp only [hh] at hw
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        cases hst : m.step q { d with randomness := fun _ => none } id parties g M h with
        | on r' L' h' =>
          have hs : ∀ n, m.step q { d with randomness := fun _ => none } id parties g M h ≠ .move (.flip n) := by
            intro n hn; rw [hn] at hst; cases hst
          rw [step_rand_of q m d r id parties g M h hs, hst]
          rw [hst] at hw
          exact ih r' id parties g L' h' none n hw hr
        | move mv =>
          rw [hst] at hw
          simp only at hw
          subst hw
          unfold Message.step at hst ⊢
          cases hM : M.message h.size with
          | some e =>
            simp only [hM] at hst
            repeat' (split at hst)
            all_goals cases hst
          | none =>
            simp only [hM] at hst ⊢
            by_cases hp : m.sender = q
            · simp only [hp, dite_true] at hst ⊢
              split at hst
              · cases hst
              · rename_i hst'
                simp only [hst', Bool.false_eq_true, ite_false]
                by_cases h0 : (m.randomness == 0) = true
                · simp only [h0, ite_true] at hst
                  repeat' (split at hst)
                  all_goals (cases hst)
                · simp only [h0, Bool.false_eq_true, ite_false] at hst ⊢
                  injection hst with h1
                  injection h1 with h2
                  obtain ⟨b, hb⟩ := Option.isSome_iff_exists.mp hr
                  rw [h2, hb]
                  simp only
                  split
                  · split <;> rfl
                  · rfl
            · simp only [hp, dite_false] at hst
              revert hst
              split <;> (try split) <;> simp
      · cases hw
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties g M h w n hw hr
    rw [walk_run_of] at hw
    rw [walk_run_of]
    by_cases hc : rparties.contains q = true
    · simp only [hc, ite_true] at hw ⊢
      generalize hx : inner.walk q { d with randomness := fun _ => none } rid rparties (Party.Reads.map (input · h) q g)
        (M.inside h.size) #[] none = x at hw
      rcases x with _ | _ | _ | n' | _ | _
      all_goals first
        | (simp [Move.under] at hw; done)
        | skip
      · simp only [Move.under] at hw
        cases hw
        have := ihInner rid rparties _ _ #[] none n hx hr
        generalize inner.walk q { d with randomness := r } rid rparties (Party.Reads.map (input · h) q g)
          (M.inside h.size) #[] none = y at this
        rcases y with _ | _ | _ | _ | _ | _ <;> simp_all [real, Move.under]
      · rw [walk_rand_of q d r inner rid rparties _ _ #[] none (by simp [hx])]
        rw [hx]
        exact ihNext id parties g _ _ _ n hw hr
      · rw [walk_rand_of q d r inner rid rparties _ _ #[] none (by simp [hx])]
        rw [hx]
        exact ihNext id parties g _ _ _ n hw hr
    · simp only [hc, Bool.false_eq_true, ite_false] at hw ⊢
      exact ihNext id parties g _ _ _ n hw hr
  | last check =>
    intro id parties g M h w n hw hr
    rw [walk_last_of] at hw
    rcases w with _ | ⟨wake, senders⟩
    · revert hw; unfold lastMove; dsimp only
      split
      · split <;> simp
      · split <;> simp
    · cases hw

/-- A real last move is an abort or the verifier's bit. -/
theorem lastMove_real (q : Party) (d : Capabilities) (id : String) (check : View Unit → Flock.V Unit) (M : Log) (h : Held)
    (hr : real (lastMove q d id check M h) = true) :
    (∃ path place reason, lastMove q d id check M h = .abort path place reason) ∨
      q = .verifier ∧ ∃ result, lastMove q d id check M h = .output [] h.size result := by
  revert hr
  unfold lastMove
  dsimp only
  split
  · split <;> simp [real]
  · rename_i hv
    simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hv
    split <;> simp [real, hv]

/-- **A list party's move**: for any party but the prover, the first entry's move its walk does not go on past, and
else, where an entry waits, a wait, and else an abort, the verifier's bit or no move. -/
theorem runs_walk (d : Capabilities) (check : View Unit → Flock.V Unit) (q : Party) (hq : q ≠ .prover) :
    ∀ (specs : List Spec) (pps : Specs.Params specs) (xs : Specs.Statements specs) {W : Type}
      (input : W → Specs.Input specs) (sid : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held)
      (w : Option Waits),
    let r := (Specs.runs specs pps xs input (.last check)).walk q d sid parties g M h w
    let ms := ((entries specs pps xs).zipIdx h.size).map fun (E, j) => (j, innerAt q hq g E j M d)
    (∀ m, ahead ms = some m → r = m) ∧
      (ahead ms = none → (w.isSome ∨ ms.any (fun (_, m) => m matches .wait _ _)) →
        ∃ wake senders, r = .wait wake senders) ∧
      (ahead ms = none → real r = true →
        (∃ path place reason, r = .abort path place reason) ∨
          q = .verifier ∧ ∃ result, r = .output [] (h.size + specs.length) result)
  | [], _, _, _, _, sid, parties, g, M, h, w => by
    simp only [Specs.runs, entries, List.zipIdx_nil, List.map_nil, ahead, firstAt, List.find?_nil, Option.map_none,
      reduceCtorEq, false_implies, implies_true, List.any_nil, Bool.false_eq_true, or_false, true_and]
    refine ⟨fun _ hw => ?_, fun _ hre => ?_⟩
    · rw [walk_last_of]
      rcases w with _ | ⟨wake, senders⟩
      · simp at hw
      · exact ⟨wake, senders, rfl⟩
    · rw [walk_last_of] at hre ⊢
      rcases w with _ | ⟨wake, senders⟩
      · simpa using lastMove_real q d sid check M h hre
      · cases hre
  | S :: rest, (pp, pps), (x, xs), _, input, sid, parties, g, M, h, w => by
    intro r ms
    have hr : r = (Order.run S.id (fun w _ => (input w).1) S.parties (S.order pp x)
        (Specs.runs rest pps xs (fun w => (input w).2) (.last check))).walk q d sid parties g M h w := rfl
    rw [walk_run_of, reads_map _ q hq] at hr
    have hms : ms = (h.size, innerAt q hq g ⟨S, pp, x⟩ h.size M d) ::
        ((entries rest pps xs).zipIdx (h.size + 1)).map fun (E, j) => (j, innerAt q hq g E j (M.outside h.size) d) := by
      simp only [ms, entries, List.zipIdx_cons, List.map_cons, List.cons.injEq, true_and]
      refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
      have : h.size + 1 ≤ j := (List.mem_zipIdx hE).1
      simp only [innerAt_outside q hq g E (show h.size ≠ j by omega)]
    have hin : innerAt q hq g ⟨S, pp, x⟩ h.size M d = (if S.parties.contains q then
        (S.order pp x).walk q d S.id S.parties (readsAt q hq g) (M.inside h.size) #[] none else .done none) := rfl
    rw [hms]
    rw [← hin] at hr
    generalize innerAt q hq g ⟨S, pp, x⟩ h.size M d = mv at hr
    rcases mv with _ | _ | _ | _ | ⟨wake, senders⟩ | bit
    rotate_left 4
    · have ih := runs_walk d check q hq rest pps xs (fun w => (input w).2) sid parties g (M.outside h.size)
        (h.push none) (some (Waits.and wake senders w))
      simp only [Array.size_push] at ih
      rw [ahead_cons]
      simp only [passes, ite_true]
      refine ⟨fun m hm => hr.trans (ih.1 m hm), fun hn _ => ?_, fun hn hre => ?_⟩
      · obtain ⟨wake', senders', h'⟩ := ih.2.1 hn (.inl rfl)
        exact ⟨wake', senders', hr.trans h'⟩
      · rw [hr] at hre ⊢
        simpa [Nat.add_assoc, Nat.add_comm 1] using ih.2.2 hn hre
    · have ih := runs_walk d check q hq rest pps xs (fun w => (input w).2) sid parties g (M.outside h.size)
        (h.push bit) w
      simp only [Array.size_push] at ih
      rw [ahead_cons]
      simp only [passes, ite_true]
      refine ⟨fun m hm => hr.trans (ih.1 m hm), fun hn hw => ?_, fun hn hre => ?_⟩
      · obtain ⟨wake', senders', h'⟩ := ih.2.1 hn (by simpa [List.any_cons] using hw)
        exact ⟨wake', senders', hr.trans h'⟩
      · rw [hr] at hre ⊢
        simpa [Nat.add_assoc, Nat.add_comm 1] using ih.2.2 hn hre
    all_goals
      rw [ahead_cons]
      simp only [passes, Bool.false_eq_true, ite_false, Option.some.injEq, reduceCtorEq, false_implies, and_true]
      exact fun m hm => hm ▸ hr

theorem innerAt_eq (E : (S : Spec) × S.Params × S.Statement) (o : String → ByteArray) (j : Nat) (M : Log)
    (d : Capabilities) {W : Type} :
    ∀ (q : Party) (hq : q ≠ .prover) (g : q.Reads W), (∀ n, q = .attester n → HEq g (o n)) →
      innerAt q hq g E j M d = entryMoveOf q E o j M d
  | .verifier, _, _, _ => rfl
  | .attester n, _, g, hg => by
    have : g = o n := eq_of_heq (hg n rfl)
    subst this
    rfl
  | .prover, hq, _, _ => absurd rfl hq

section Sim

variable (specs : List Spec) (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement)
  (device : Party → Nat → Capabilities)

/-- **A list party's move in the game**: for any party but the prover, the first entry's move its walk does not go on
past (`entryMoveOf`), and else a wait where an entry waits, and else an abort, the verifier's bit or no move. -/
theorem moveAt_all (q : Party) (hq : q ≠ .prover) (σ : State) (turn : Turn) (r : Nat → Option ByteArray) :
    let ms := (entries specs pp x).zipIdx.map fun (E, j) =>
      (j, entryMoveOf q E turn.observed j (holdsAt device σ q) (deviceAt device σ q r))
    let mv := moveAt (fun p g => build (Spec.all specs) pp p x g) device σ turn r q
    (∀ m, ahead ms = some m → mv = m) ∧
      (ahead ms = none → ms.any (fun (_, m) => m matches .wait _ _) → ∃ wake senders, mv = .wait wake senders) ∧
      (ahead ms = none → real mv = true →
        (∃ path place reason, mv = .abort path place reason) ∨
          q = .verifier ∧ ∃ result, mv = .output [] specs.length result) := by
  intro ms mv
  obtain ⟨g, hg, hmv⟩ : ∃ g : q.Reads (Spec.all specs).Input, (∀ n, q = .attester n → HEq g (turn.observed n)) ∧
      mv = build (Spec.all specs) pp q x g (holdsAt device σ q) (deviceAt device σ q r) := by
    cases q with
    | prover => exact absurd rfl hq
    | verifier => exact ⟨(), fun _ h => Party.noConfusion h, rfl⟩
    | attester n => exact ⟨turn.observed n, fun n' h => by injection h with h; subst h; rfl, rfl⟩
  · have H := runs_walk (deviceAt device σ q r) (fun view => if view.held.accepts then pure () else throw ALL) q hq
      specs pp x (fun input => input) (Spec.all specs).id (Spec.all specs).parties g (holdsAt device σ q) #[] none
    have hms : ((entries specs pp x).zipIdx (#[] : Held).size).map
        (fun (E, j) => (j, innerAt q hq g E j (holdsAt device σ q) (deviceAt device σ q r))) = ms := by
      simp only [Array.size_empty, ms]
      refine List.map_congr_left fun ⟨E, j⟩ _ => ?_
      rw [innerAt_eq E turn.observed j _ _ q hq g hg]
    rw [← hms, hmv]
    refine ⟨H.1, fun hn hw => H.2.1 hn (.inr hw), fun hn hre => ?_⟩
    have := H.2.2 hn hre
    rw [Array.size_empty, Nat.zero_add] at this
    exact this

end Sim

/-- **Entry `k`'s move in the list is the entry party's own**, for any party `q` but the prover, where what `q` holds
of entry `k` is what it holds of the entry's run, the counts are equal and `q`'s device stores the same under each id
the entry uses. -/
theorem entry_move_of (device : Party → Nat → Capabilities) (S : Spec) (ppS : S.Params) (xS : S.Statement) (k : Nat)
    (σL σS : State) {q : Party} (hq : q ≠ .prover) (hsh : shared σS.run.log = shared (σL.run.log.inside k))
    (har : ∀ t, σS.arrival t q = σL.arrival t q)
    (hcount : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits)
    (hkept : ∀ id, Uses S ppS xS id → lookup σS.run.kept q id = lookup σL.run.kept q id)
    (r : Nat → Option ByteArray) (turn : Turn) :
    entryMoveOf q ⟨S, ppS, xS⟩ turn.observed k (holdsAt device σL q) (deviceAt device σL q r) =
      if S.parties.contains q then moveAt (fun p g => build S ppS p xS g) device σS turn r q
      else .done none := by
  unfold entryMoveOf
  split
  · have hd : deviceAt device σS q r = { deviceAt device σL q r with
        kept := fun id => (lookup σS.run.kept q id).or ((device q (σL.run.log.size + σL.run.waits)).kept id) } := by
      simp only [deviceAt, hcount, lookup]
    have hw : ∀ (g : q.Reads S.Input), build S ppS q xS g ((holdsAt device σL q).inside k) (deviceAt device σL q r) =
        build S ppS q xS g (holdsAt device σS q) (deviceAt device σS q r) := by
      intro g
      rw [holdsAt_entry_of device σL σS k hq hsh har, hd]
      refine (walk_kept_of _ _ _ _ _ _ _ _ _ _ fun i hi => ?_).symm
      have hu : Uses S ppS xS i := hi
      simp only [deviceAt]
      rw [hkept i hu]
      rfl
    cases q with
    | prover => exact absurd rfl hq
    | verifier => exact hw ()
    | attester n => exact hw (turn.observed n)
  · rfl

end Core.Spec.AllWith
