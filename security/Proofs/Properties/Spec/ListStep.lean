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

theorem step_randomness {W : Type} (m : Message W) (d : Device) (r : Nat → Option ByteArray) (id : String)
    (parties : List Party) (M : Log) (h : Held)
    (hs : ∀ n, m.step .verifier { d with randomness := fun _ => none } id parties () M h ≠ .move (.flip n)) :
    m.step .verifier { d with randomness := r } id parties () M h =
      m.step .verifier { d with randomness := fun _ => none } id parties () M h := by
  unfold Message.step at hs ⊢
  cases hM : M.message h.size with
  | some e => simp only [hM]
  | none =>
    simp only [hM] at hs ⊢
    by_cases hp : m.sender = .verifier
    · simp only [hp, dite_true] at hs ⊢
      split
      · rfl
      · rename_i hst
        simp only [hst] at hs ⊢
        by_cases h0 : (m.randomness == 0) = true
        · simp only [h0, ite_true]
        · simp [h0] at hs
    · simp only [hp, dite_false]

/-- A move the walk goes on past, with no randomness, is the walk's move with any. -/
theorem walk_randomness (d : Device) (r : Nat → Option ByteArray) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits),
    passes (O.walk .verifier { d with randomness := fun _ => none } id parties () M h w) = true →
    O.walk .verifier { d with randomness := r } id parties () M h w =
      O.walk .verifier { d with randomness := fun _ => none } id parties () M h w := by
  induction O with
  | round m next ih =>
    intro id parties M h w hw
    rw [walk_round] at hw
    rw [walk_round, walk_round]
    split
    · rename_i hh
      simp only [hh, ite_true] at hw
      exact ih none id parties M _ w hw
    · rename_i hh
      simp only [hh] at hw
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        have hs : ∀ n, m.step .verifier { d with randomness := fun _ => none } id parties () M h ≠ .move (.flip n) := by
          intro n hn
          rw [hn] at hw
          simp [passes] at hw
        rw [step_randomness m d r id parties M h hs]
        split
        · rfl
        · rename_i r' L' h' hs'
          rw [hs'] at hw
          exact ih r' id parties L' h' none hw
      · rfl
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties M h w hw
    rw [walk_run] at hw
    rw [walk_run, walk_run]
    have hin : passes (innerOf { d with randomness := fun _ => none } rid rparties inner (M.inside h.size)) = true →
        innerOf { d with randomness := r } rid rparties inner (M.inside h.size) =
          innerOf { d with randomness := fun _ => none } rid rparties inner (M.inside h.size) := by
      unfold innerOf
      split
      · exact ihInner rid rparties _ #[] none
      · intro; rfl
    generalize hx : innerOf { d with randomness := fun _ => none } rid rparties inner (M.inside h.size) = x at hw hin
    rcases x with _ | _ | _ | _ | _ | _
    all_goals first
      | (simp [Move.under, passes] at hw; done)
      | (rw [hin rfl]; exact ihNext id parties _ _ _ hw)
  | last check =>
    intro id parties M h w hw
    rw [walk_last, walk_last]
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier]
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

/-- Two entries of the list's log the prover against entry `k` cannot tell apart. -/
abbrev Same (k : Nat) (e e' : Entry) : Prop := e = e' ∨ (Hidden k e ∧ Hidden k e' ∧ e.time = e'.time)

theorem forall₂_size {k : Nat} {l l' : Log} (h : List.Forall₂ (Same k) l.toList l'.toList) : l.size = l'.size := by
  have := h.length_eq
  simpa using this

theorem forall₂_of_prover {k : Nat} {l l' : Log} (h : List.Forall₂ (Same k) l.toList l'.toList) :
    l.of .prover = l'.of .prover := by
  apply Array.ext'
  simp only [Log.of, Array.toList_filter]
  generalize l.toList = a, l'.toList = b at h
  induction h with
  | nil => rfl
  | @cons e e' t t' hr _ ih =>
    rcases hr with rfl | ⟨⟨_, hs, hp⟩, ⟨_, hs', hp'⟩, _⟩
    · rw [List.filter_cons, List.filter_cons, ih]
    · have h1 : (e.sender == .prover || e.receivers.contains .prover) = false := by simp [hs, hp]
      have h2 : (e'.sender == .prover || e'.receivers.contains .prover) = false := by simp [hs', hp']
      rw [List.filter_cons, List.filter_cons, h1, h2, ih]
      rfl

theorem forall₂_inside {k j : Nat} (hj : j ≠ k) {l l' : Log} (h : List.Forall₂ (Same k) l.toList l'.toList) :
    l.inside j = l'.inside j := by
  apply Array.ext'
  simp only [Log.inside, Array.toList_filterMap]
  generalize l.toList = a, l'.toList = b at h
  induction h with
  | nil => rfl
  | @cons e e' t t' hr _ ih =>
    rcases hr with rfl | ⟨⟨hk, _, _⟩, ⟨hk', _, _⟩, _⟩
    · rw [List.filterMap_cons, List.filterMap_cons, ih]
    · rcases e with ⟨_ | ⟨a, r⟩, _, _, _, _, _⟩ <;> simp at hk
      rcases e' with ⟨_ | ⟨a', r'⟩, _, _, _, _, _⟩ <;> simp at hk'
      subst hk hk'
      have hb : (a' == j) = false := by simpa using Ne.symm hj
      rw [List.filterMap_cons, List.filterMap_cons]
      simp only [hb, Bool.false_eq_true, ite_false]
      exact ih

theorem seenAt_agree (device : Party → Nat → Device) {k : Nat} {uses : String → Prop} {τ σ : State}
    (h : Agree k uses τ σ) : seenAt device τ = seenAt device σ := by
  have hk : ∀ id, lookup τ.run.kept .prover id = lookup σ.run.kept .prover id :=
    fun id => h.kept .prover id (by simp)
  simp only [seenAt, interaction.holds, forall₂_of_prover h.log, forall₂_size h.log, h.waits, h.coins]
  congr 1
  funext id
  exact hk id

theorem entryMove_agree (device : Party → Nat → Device) {k : Nat} {uses : String → Prop} {τ σ : State}
    (h : Agree k uses τ σ) (E : (S : Spec) × S.Params × S.Statement) {j : Nat} (hj : j ≠ k)
    (hE : ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i) (r : Nat → Option ByteArray) :
    entryMove E j (holdsAt device τ .verifier) (deviceAt device τ .verifier r) =
      entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r) := by
  unfold entryMove
  split
  · have hheld : (holdsAt device τ .verifier).inside j = (holdsAt device σ .verifier).inside j := by
      unfold holdsAt
      rw [inside_map, inside_map, of_inside, of_inside, forall₂_inside hj h.log, h.arrival]
    have hd : deviceAt device τ .verifier r = { deviceAt device σ .verifier r with
        kept := fun id => (lookup τ.run.kept .verifier id).or
          ((device .verifier (σ.run.log.size + σ.run.waits)).kept id) } := by
      simp only [deviceAt, forall₂_size h.log, h.waits, lookup]
    simp only [build]
    rw [hheld, hd]
    refine walk_kept _ _ _ _ _ _ _ _ fun i hi => ?_
    simp only [deviceAt]
    rw [h.kept .verifier i fun ⟨_, hu⟩ => hE i hi hu]
    rfl
  · rfl

section Plan

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover)

theorem movesWith_agree {uses : String → Prop} {τ σ : State} (h : Agree k uses τ σ)
    (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i)
    (r : Nat → Option ByteArray) (mk : Move) :
    movesWith specs pp x k device τ r mk = movesWith specs pp x k device σ r mk := by
  simp only [movesWith]
  refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
  by_cases hj : j = k
  · simp [hj]
  · simp only [hj, ite_false, entryMove_agree device h E hj (hdisj E j hE hj) r]

theorem verifierMove_agree {uses : String → Prop} {τ σ : State} (h : Agree k uses τ σ)
    (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i)
    (r : Nat → Option ByteArray) (mk : Move) :
    verifierMove specs pp x k device τ r mk = verifierMove specs pp x k device σ r mk := by
  simp only [verifierMove, movesWith_agree specs pp x k device h hdisj]

theorem below_agree {uses : String → Prop} {τ σ : State} (h : Agree k uses τ σ)
    (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i) :
    below specs pp x k device τ = below specs pp x k device σ := by
  simp only [below, movesWith_agree specs pp x k device h hdisj]

/-- **What the prover against entry `k` plans depends on what it can tell of the list's state.** -/
theorem plan_agree {uses : String → Prop} {τ σ : State} (h : Agree k uses τ σ)
    (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i) :
    plan specs pp x k device P τ = plan specs pp x k device P σ := by
  simp only [plan, seenAt_agree device h, h.seen, below_agree specs pp x k device h hdisj,
    verifierMove_agree specs pp x k device h hdisj]

end Plan

theorem eraseDups_provers (l : List Party) (hl : ∀ p ∈ l, p = .prover) (hne : l ≠ []) : l.eraseDups = [.prover] := by
  match l, hne with
  | a :: rest, _ =>
    have ha := hl a (by simp)
    subst ha
    rw [List.eraseDups_cons]
    have : rest.filter (fun b => !b == Party.prover) = [] := by
      rw [List.filter_eq_nil_iff]
      intro b hb
      simp [hl b (by simp [hb])]
    rw [this]
    rfl

theorem list_parties (specs : List Spec) (h2 : ∀ S ∈ specs, ∀ p ∈ S.parties, p = .prover ∨ p = .verifier)
    (hp : ∃ S ∈ specs, Party.prover ∈ S.parties) :
    (Spec.list specs).parties = [.verifier, .prover] := by
  simp only [Spec.list]
  rw [List.eraseDups_cons]
  congr 1
  apply eraseDups_provers
  · intro p hpm
    simp only [List.mem_filter, List.mem_flatMap] at hpm
    obtain ⟨⟨S, hS, hpS⟩, hne⟩ := hpm
    rcases h2 S hS p hpS with h | h
    · exact h
    · subst h; simp at hne
  · obtain ⟨S, hS, hpS⟩ := hp
    intro hnil
    have : Party.prover ∈ (specs.flatMap (·.parties)).filter (fun b => !b == Party.verifier) := by
      simp only [List.mem_filter, List.mem_flatMap]
      exact ⟨⟨S, hS, hpS⟩, by decide⟩
    rw [hnil] at this
    simp at this

theorem proverOf_turn (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (device : Party → Nat → Device) (P : Prover) {uses : String → Prop} {σL σS : State}
    (h : Rel specs pp x k uses device P σL σS)
    (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i) :
    (proverOf specs pp x k device P).turn device σS = turnOf (plan specs pp x k device P σL) := by
  simp only [Prover.turn, proverOf, plan_agree specs pp x k device P h.replay hdisj]

/-- A move the walk makes with no randomness that is not a flip is its move with any. -/
theorem walk_randomness' (d : Device) (r : Nat → Option ByteArray) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits),
    (∀ n, O.walk .verifier { d with randomness := fun _ => none } id parties () M h w ≠ .flip n) →
    O.walk .verifier { d with randomness := r } id parties () M h w =
      O.walk .verifier { d with randomness := fun _ => none } id parties () M h w := by
  induction O with
  | round m next ih =>
    intro id parties M h w hw
    rw [walk_round] at hw
    rw [walk_round, walk_round]
    split
    · rename_i hh
      simp only [hh, ite_true] at hw
      exact ih none id parties M _ w hw
    · rename_i hh
      simp only [hh] at hw
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        have hs : ∀ n, m.step .verifier { d with randomness := fun _ => none } id parties () M h ≠ .move (.flip n) := by
          intro n hn
          rw [hn] at hw
          exact hw n rfl
        rw [step_randomness m d r id parties M h hs]
        split
        · rfl
        · rename_i r' L' h' hs'
          rw [hs'] at hw
          exact ih r' id parties L' h' none hw
      · rfl
  | run rid input rparties inner next ihInner ihNext =>
    intro id parties M h w hw
    rw [walk_run] at hw
    rw [walk_run, walk_run]
    have hin : (∀ n, innerOf { d with randomness := fun _ => none } rid rparties inner (M.inside h.size) ≠ .flip n) →
        innerOf { d with randomness := r } rid rparties inner (M.inside h.size) =
          innerOf { d with randomness := fun _ => none } rid rparties inner (M.inside h.size) := by
      unfold innerOf
      split
      · exact ihInner rid rparties _ #[] none
      · intro; rfl
    generalize hx : innerOf { d with randomness := fun _ => none } rid rparties inner (M.inside h.size) = x at hw hin
    rcases x with _ | _ | _ | n | _ | _
    · rw [hin (by simp)]
    · rw [hin (by simp)]
    · rw [hin (by simp)]
    · exact absurd rfl (hw n)
    · rw [hin (by simp)]; exact ihNext id parties _ _ _ hw
    · rw [hin (by simp)]; exact ihNext id parties _ _ _ hw
  | last check =>
    intro id parties M h w hw
    rw [walk_last, walk_last]
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier]
    · rfl

theorem real_under (m : Move) (k : Nat) : real (m.under k) = real m := by
  cases m <;> rfl

/-- Where the walk with no randomness flips `n` bytes, it makes a message, a bit or an abort once its device has
them. -/
theorem walk_flip (d : Device) (r : Nat → Option ByteArray) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (n : Nat),
    O.walk .verifier { d with randomness := fun _ => none } id parties () M h w = .flip n → (r n).isSome →
    real (O.walk .verifier { d with randomness := r } id parties () M h w) = true := by
  induction O with
  | round m next ih =>
    intro id parties M h w n hw hr
    rw [walk_round] at hw
    rw [walk_round]
    split
    · rename_i hh
      simp only [hh, ite_true] at hw
      exact ih none id parties M _ w n hw hr
    · rename_i hh
      simp only [hh] at hw
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        cases hst : m.step .verifier { d with randomness := fun _ => none } id parties () M h with
        | on r' L' h' =>
          have hs : ∀ n, m.step .verifier { d with randomness := fun _ => none } id parties () M h ≠ .move (.flip n) := by
            intro n hn; rw [hn] at hst; cases hst
          rw [step_randomness m d r id parties M h hs, hst]
          rw [hst] at hw
          exact ih r' id parties L' h' none n hw hr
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
            by_cases hp : m.sender = .verifier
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
    intro id parties M h w n hw hr
    rw [walk_run] at hw
    rw [walk_run]
    unfold innerOf at hw ⊢
    by_cases hc : rparties.contains .verifier = true
    · simp only [hc, ite_true] at hw ⊢
      generalize hx : inner.walk .verifier { d with randomness := fun _ => none } rid rparties () (M.inside h.size) #[] none = x at hw
      rcases x with _ | _ | _ | n' | _ | _
      all_goals first
        | (simp [Move.under] at hw; done)
        | skip
      · simp only [Move.under] at hw
        cases hw
        have := ihInner rid rparties _ #[] none n hx hr
        generalize inner.walk .verifier { d with randomness := r } rid rparties () (M.inside h.size) #[] none = y at this
        rcases y with _ | _ | _ | _ | _ | _ <;> simp_all [real, Move.under]
      · rw [walk_randomness' d r inner rid rparties _ #[] none (by simp [hx])]
        rw [hx]
        exact ihNext id parties _ _ _ n hw hr
      · rw [walk_randomness' d r inner rid rparties _ #[] none (by simp [hx])]
        rw [hx]
        exact ihNext id parties _ _ _ n hw hr
    · simp only [hc, Bool.false_eq_true, ite_false] at hw ⊢
      exact ihNext id parties _ _ _ n hw hr
  | last check =>
    intro id parties M h w n hw hr
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier] at hw
      split at hw <;> cases hw
    · cases hw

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

theorem firstAt_map_none {α : Type} (f0 f1 : α → Nat × Move) :
    ∀ l : List α, (∀ e ∈ l, passes (f0 e).2 = true → f1 e = f0 e) → firstAt (l.map f0) = none →
      firstAt (l.map f1) = none
  | [], _, _ => rfl
  | e :: rest, h, h0 => by
    simp only [firstAt, List.map_cons, List.find?_cons] at h0 ⊢
    by_cases hp : passes (f0 e).2 = true
    · rw [h e (by simp) hp]
      simp only [hp, Bool.not_true] at h0 ⊢
      exact firstAt_map_none f0 f1 rest (fun e' he' => h e' (by simp [he'])) h0
    · simp [hp] at h0

theorem firstAt_map_some {α : Type} (f0 f1 : α → Nat × Move) :
    ∀ l : List α, (∀ e ∈ l, passes (f0 e).2 = true → f1 e = f0 e) → ∀ j a, firstAt (l.map f0) = some (j, a) →
      (∀ e ∈ l, f0 e = (j, a) → passes (f1 e).2 = false) →
      ∃ e ∈ l, f0 e = (j, a) ∧ firstAt (l.map f1) = some (f1 e)
  | [], _, _, _, h0, _ => by simp [firstAt] at h0
  | e :: rest, h, j, a, h0, hc => by
    simp only [firstAt, List.map_cons, List.find?_cons] at h0 ⊢
    by_cases hp : passes (f0 e).2 = true
    · rw [h e (by simp) hp]
      simp only [hp, Bool.not_true] at h0 ⊢
      obtain ⟨e', he', h1, h2⟩ := firstAt_map_some f0 f1 rest (fun e' he' => h e' (by simp [he'])) j a h0
        (fun e' he' => hc e' (by simp [he']))
      exact ⟨e', by simp [he'], h1, h2⟩
    · simp only [hp, Bool.not_false] at h0
      have he : f0 e = (j, a) := by simpa using h0
      have h1 := hc e (by simp) he
      exact ⟨e, by simp, he, by simp [h1]⟩

theorem firstAt_zipIdx_ge {α : Type} (g : α → Nat → Move) :
    ∀ (es : List α) (n j : Nat) (a : Move), firstAt ((es.zipIdx n).map fun (e, j) => (j, g e j)) = some (j, a) → n ≤ j
  | [], _, _, _, h => by simp [firstAt] at h
  | e :: rest, n, j, a, h => by
    simp only [firstAt, List.zipIdx_cons, List.map_cons, List.find?_cons] at h
    split at h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h; omega
    · have := firstAt_zipIdx_ge g rest (n + 1) j a h; omega

theorem firstAt_below {α : Type} (k : Nat) (g1 g2 : α → Nat → Move) (hg : ∀ e j, j ≠ k → g1 e j = g2 e j) :
    ∀ (es : List α) (n j : Nat) (a : Move), firstAt ((es.zipIdx n).map fun (e, j) => (j, g1 e j)) = some (j, a) →
      j < k → firstAt ((es.zipIdx n).map fun (e, j) => (j, g2 e j)) = some (j, a)
  | [], _, _, _, h, _ => by simp [firstAt] at h
  | e :: rest, n, j, a, h, hj => by
    by_cases hn : n = k
    · have := firstAt_zipIdx_ge g1 (e :: rest) n j a h; omega
    · simp only [firstAt, List.zipIdx_cons, List.map_cons, List.find?_cons, hg e n hn] at h ⊢
      split at h
      · exact h
      · exact firstAt_below k g1 g2 hg rest (n + 1) j a h hj

theorem firstMove_two (a b : Move) :
    firstMove [(.verifier, a), (.prover, b)] =
      if real a ∧ real b then (if b.position < a.position then some (.prover, b) else some (.verifier, a))
      else if real a then some (.verifier, a) else if real b then some (.prover, b) else none := by
  cases a <;> cases b <;> simp [firstMove, pickNext, Party.ahead, real]

theorem pickOf_two (first : Bool) (a b : Move) :
    pickOf first [(.verifier, a), (.prover, b)] =
      if first ∧ real b then some (.prover, b)
      else if real a ∧ real b then (if b.position < a.position then some (.prover, b) else some (.verifier, a))
      else if real a then some (.verifier, a) else if real b then some (.prover, b) else none := by
  unfold pickOf
  rw [firstMove_two]
  cases first <;> cases a <;> cases b <;> simp [firstMove, pickNext, real]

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
