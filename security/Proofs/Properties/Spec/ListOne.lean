module

public import Proofs.Properties.Spec.ListStep

/-!
# One step of the list's game and of the entry's

The move each game's step makes where the prover against entry `k` follows its plan at the list's state: the list's
step and the entry's make the same move inside entry `k`, or the entry's is its own message to no one or a wait while
the list's makes none inside entry `k`. `one_step` is the simulation one step on, coin for coin: where both steps go
on, the simulation relates the next states (`Rel`), the entry's prover's device having flipped the list verifier's
bytes and the list prover's side by side.
-/

@[expose] public section

namespace Core.Spec.ListSim

open Core Properties.Spec.Loop

/-- Every place a real move's position starts at is after `k`. -/
def High (k : Nat) (a : Move) : Prop := ∀ j rest, a.position = j :: rest → k < j

theorem position_under (a : Move) (k : Nat) (h : real a = true) : (a.under k).position = k :: a.position := by
  cases a <;> simp_all [real, Move.under, Move.position]

theorem position_ne_nil (a : Move) (h : real a = true) : a.position ≠ [] := by
  cases a <;> simp_all [real, Move.position]

theorem under_strip (k : Nat) (m : Move) (h : inEntry k m = true) : (strip m).under k = m := by
  rcases m with ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | _ | _ | _ <;>
    simp_all [inEntry, strip, Move.under]

theorem real_strip (m : Move) : real (strip m) = real m := by
  rcases m with ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | _ | _ | _ <;> rfl

theorem passes_of_real {a : Move} (h : real a = true) : passes a = false := by
  cases a <;> simp_all [passes, real]

theorem high_of (k : Nat) (m : Move) (hin : inEntry k m = false) (hb : beats k m = false) : High k m := by
  intro j rest hj
  rcases m with ⟨_ | ⟨i, run⟩, place⟩ | ⟨_ | ⟨i, run⟩, place⟩ | ⟨_ | ⟨i, run⟩, place⟩ | _ | _ | _ <;>
    simp only [Move.position, List.nil_append, List.cons_append, List.cons.injEq, List.ne_cons_self] at hj <;>
    simp_all [inEntry, beats, Move.position] <;> omega

theorem pickOf_mem {first : Bool} {ms : List (Party × Move)} {q : Party} {mv : Move}
    (h : pickOf first ms = some (q, mv)) : (q, mv) ∈ ms := by
  have key : ∀ (l : List (Party × Move)) (init : Option (Party × Move)),
      (∀ x, init = some x → x ∈ ms) → (∀ x ∈ l, x ∈ ms) →
      ∀ x, l.foldl pickNext init = some x → x ∈ ms := by
    intro l
    induction l with
    | nil => intro init hi _ x hx; exact hi x hx
    | cons a l ih =>
      intro init hi hl x hx
      refine ih _ ?_ (fun y hy => hl y (by simp [hy])) x hx
      intro y hy
      cases init with
      | none => cases hy; exact hl a (by simp)
      | some e =>
        simp only [pickNext] at hy
        split_ifs at hy <;> cases hy
        all_goals first | exact hl a (by simp) | exact hi _ rfl
  have hf : ∀ (l : List (Party × Move)), (∀ x ∈ l, x ∈ ms) → ∀ x, firstMove l = some x → x ∈ ms := by
    intro l hl x hx
    exact key _ none (by simp) (fun y hy => hl y (List.mem_of_mem_filter hy)) x hx
  unfold pickOf at h
  split at h
  · rcases ho : firstMove (ms.filter fun (p, _) => p == .prover) with _ | y
    · rw [ho] at h; exact hf ms (fun _ h => h) _ h
    · rw [ho] at h; cases h; exact hf _ (fun y hy => List.mem_of_mem_filter hy) _ ho
  · exact hf ms (fun _ h => h) _ h

theorem firstAt_zipIdx_some {α : Type*} (g : α → Nat → Move) (l : List α) (j : Nat) (a : Move) :
    firstAt ((l.zipIdx).map fun (e, j) => (j, g e j)) = some (j, a) ↔
      ∃ h : j < l.length, a = g l[j] j ∧ passes a = false ∧ ∀ i (hi : i < j), passes (g l[i] i) = true := by
  unfold firstAt
  rw [List.find?_eq_some_iff_getElem]
  constructor
  · rintro ⟨hp, i, hi, he, hall⟩
    simp only [List.length_map, List.length_zipIdx] at hi
    simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    refine ⟨hi, rfl, by simpa using hp, fun i' hi' => ?_⟩
    have := hall i' hi'
    simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add] at this
    simpa using this
  · rintro ⟨h, rfl, hp, hall⟩
    refine ⟨by simpa using hp, j, by simpa using h, by simp, fun i' hi' => ?_⟩
    simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
    simpa using hall i' hi'

theorem firstAt_zipIdx_none {α : Type*} (g : α → Nat → Move) (l : List α) :
    firstAt ((l.zipIdx).map fun (e, j) => (j, g e j)) = none ↔ ∀ i (hi : i < l.length), passes (g l[i] i) = true := by
  unfold firstAt
  rw [List.find?_eq_none]
  constructor
  · intro h i hi
    have := h (i, g l[i] i) (List.mem_map.mpr ⟨(l[i], i), List.mem_zipIdx_iff_getElem?.mpr (by simp [hi]), rfl⟩)
    simpa using this
  · rintro h ⟨j, a⟩ hm
    obtain ⟨⟨e, i⟩, he, hx⟩ := List.mem_map.mp hm
    simp only [Prod.mk.injEq] at hx
    obtain ⟨rfl, rfl⟩ := hx
    obtain ⟨hi, rfl⟩ : ∃ hi : i < l.length, e = l[i] := by
      have := List.mem_zipIdx_iff_getElem?.mp he
      rw [List.getElem?_eq_some_iff] at this
      obtain ⟨hi, h2⟩ := this
      exact ⟨hi, h2.symm⟩
    simpa using h i hi

theorem deviceAt_rand (device : Party → Nat → Device) (σ : State) (p : Party) (r : Nat → Option ByteArray) :
    deviceAt device σ p r = { deviceAt device σ p (fun _ => none) with randomness := r } := rfl

section Moves

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

theorem movesWith_none (σ : State) (r : Nat → Option ByteArray) (mk : Move) :
    firstAt (movesWith specs pp x k device σ r mk) = none ↔
      ∀ i (hi : i < (entries specs pp x).length), passes (if i = k then mk else
        entryMove (entries specs pp x)[i] i (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) = true :=
  firstAt_zipIdx_none (fun E j => if j = k then mk else
    entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) _

end Moves

theorem high_under (k j : Nat) (b : Move) (hj : k < j) : High k (b.under j) := by
  intro i rest h
  cases b <;> simp_all [Move.under, Move.position]

theorem pickOf_real {first : Bool} {ms : List (Party × Move)} {q : Party} {mv : Move}
    (h : pickOf first ms = some (q, mv)) : real mv = true := by
  have key : ∀ (l : List (Party × Move)) (init : Option (Party × Move)),
      (∀ x, init = some x → real x.2 = true) → (∀ x ∈ l, real x.2 = true) →
      ∀ x, l.foldl pickNext init = some x → real x.2 = true := by
    intro l
    induction l with
    | nil => intro init hi _ x hx; exact hi x hx
    | cons a l ih =>
      intro init hi hl x hx
      refine ih _ ?_ (fun y hy => hl y (by simp [hy])) x hx
      intro y hy
      cases init with
      | none => cases hy; exact hl a (by simp)
      | some e =>
        simp only [pickNext] at hy
        split_ifs at hy <;> cases hy
        all_goals first | exact hl a (by simp) | exact hi _ rfl
  have hf : ∀ (l : List (Party × Move)) x, firstMove l = some x → real x.2 = true := by
    intro l x hx
    refine key _ none (by simp) (fun y hy => ?_) x hx
    have := (List.mem_filter.mp hy).2
    rcases y with ⟨_, _ | _ | _ | _ | _ | _⟩ <;> first | rfl | cases this
  unfold pickOf at h
  split at h
  · rcases ho : firstMove (ms.filter fun (p, _) => p == .prover) with _ | y
    · rw [ho] at h; exact hf ms _ h
    · rw [ho] at h; cases h; exact hf _ _ ho
  · exact hf ms _ h

/-- What the devices store after a step that sends `e` by `q`'s move `mv`. -/
def keptMv (q : Party) (mv : Move) (e : Entry) (kept : List (Party × String × ByteArray)) :
    List (Party × String × ByteArray) :=
  match mv with
  | .send _ _ _ _ spec _ true => (q, spec, e.bytes) :: kept
  | _ => kept

section Same

variable {k : Nat} {sendS sendL : Party → String → Option String → ByteArray → Flock.V ByteArray} {fS fL : Bool}
  {msS msL : List (Party × Move)} {runS runL : Run} {q : Party} {mv : Move}
  (hsend : ∀ spec pg bytes, sendS q spec pg bytes = sendL q spec pg bytes)
  (hc : runS.log.size + runS.waits = runL.log.size + runL.waits)
  (hS : pickOf fS msS = some (q, mv)) (hL : pickOf fL msL = some (q, mv.under k))

include hsend hc hS hL in
/-- **Where both steps make the same move**, the entry's inside entry `k` of the list's, and both go on, each pushes
the same message, the list's inside entry `k`, and each device stores the same. -/
theorem same_inr (RS RL : Run) (h1 : step sendS fS msS runS = .inr RS) (h2 : step sendL fL msL runL = .inr RL) :
    ∃ e : Entry, RS.log = runS.log.push e ∧ RL.log = runL.log.push { e with run := k :: e.run } ∧
      RS.waits = runS.waits ∧ RL.waits = runL.waits ∧ e.sender = q ∧ e.time = runS.log.size + runS.waits ∧
      ((∃ spec pg kp, mv = .send e.run e.place e.receivers e.bytes spec pg kp ∨
          ∃ bytes, mv = .send e.run e.place e.receivers bytes spec pg kp) ∨
        (q = .verifier ∧ e.receivers = [] ∧ ∃ result, mv = .output e.run e.place result)) ∧
      RS.kept = keptMv q mv e runS.kept ∧ RL.kept = keptMv q mv e runL.kept := by
  unfold step at h1 h2
  rw [hS] at h1
  rw [hL] at h2
  rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | ⟨run, place, result⟩ | ⟨run, place, reason⟩ | _ | _ | _
  · dsimp only [Move.under] at h1 h2
    rw [← hsend] at h2
    cases hs : sendS q spec pg bytes with
    | error e => rw [hs] at h1; cases h1
    | ok sent =>
      rw [hs] at h1 h2
      simp only [Sum.inr.injEq] at h1 h2
      subst h1 h2
      refine ⟨⟨run, place, q, rs, sent, runS.log.size + runS.waits⟩, rfl, by simp [hc], rfl, rfl, rfl, rfl,
        .inl ⟨spec, pg, kp, .inr ⟨bytes, rfl⟩⟩, ?_⟩
      cases kp <;> exact ⟨rfl, rfl⟩
  · cases q with
    | verifier =>
      simp only [Move.under, List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h2
      cases run with
      | nil => simp at h1
      | cons j r =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h1
        subst h1 h2
        exact ⟨⟨j :: r, place, .verifier, [], if result.isOk then ACCEPT else REJECT, runS.log.size + runS.waits⟩,
          rfl, by simp [hc], rfl, rfl, rfl, rfl, .inr ⟨rfl, rfl, result, rfl⟩, rfl, rfl⟩
    | prover => simp at h1
    | attester n => simp at h1
  · cases h1
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])

include hsend hc hS hL in
/-- **Where both steps make the same move and the entry's ends the run**, the list's ends it too, or the move is the
verifier's bit of the entry's run, which the list pushes inside entry `k` and goes on. -/
theorem same_inl (RS : Run) (h1 : step sendS fS msS runS = .inl RS) :
    (∃ RL, step sendL fL msL runL = .inl RL) ∨
      ∃ RL place result, step sendL fL msL runL = .inr RL ∧ q = .verifier ∧ mv = .output [] place result ∧
        RS.bit = result.isOk ∧
        RS.log = runS.log.push ⟨[], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          runS.log.size + runS.waits⟩ ∧
        RL.log = runL.log.push ⟨[k], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          runS.log.size + runS.waits⟩ := by
  unfold step at h1 ⊢
  rw [hS] at h1
  rw [hL]
  rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | ⟨run, place, result⟩ | ⟨run, place, reason⟩ | _ | _ | _
  · dsimp only [Move.under] at h1 ⊢
    rw [← hsend]
    cases hs : sendS q spec pg bytes with
    | error e => exact .inl ⟨_, rfl⟩
    | ok sent => rw [hs] at h1; cases h1
  · cases q with
    | verifier =>
      cases run with
      | nil =>
        simp only [List.isEmpty_nil, ite_true, Sum.inl.injEq] at h1
        subst h1
        refine .inr ⟨_, place, result, rfl, rfl, rfl, rfl, rfl, by simp [hc]⟩
      | cons j r => simp at h1
    | prover => exact .inl ⟨_, rfl⟩
    | attester n => exact .inl ⟨_, rfl⟩
  · exact .inl ⟨_, rfl⟩
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])

end Same

theorem inside_push_in (L : Log) (k : Nat) (e : Entry) :
    Log.inside (L.push { e with run := k :: e.run }) k = (L.inside k).push e := by
  simp [Log.inside]

theorem inside_push_out (L : Log) (k : Nat) (e : Entry) (h : e.run.head? ≠ some k) :
    Log.inside (L.push e) k = L.inside k := by
  rcases e with ⟨_ | ⟨j, run⟩, place, sender, receivers, bytes, time⟩
  · simp [Log.inside]
  · have : j ≠ k := by simpa using h
    simp [Log.inside, this]

theorem shared_push (L : Log) (e : Entry) :
    shared (L.push e) = if e.sender != .prover || e.receivers.any (· != .prover) then (shared L).push e else shared L := by
  simp only [shared, Array.filter_push]

theorem shared_push_hidden (L : Log) (e : Entry) (hs : e.sender = .prover) (hr : e.receivers = []) :
    shared (L.push e) = shared L := by
  rw [shared_push]; simp [hs, hr]

theorem lookup_cons (kept : List (Party × String × ByteArray)) (q : Party) (spec : String) (b : ByteArray) (p : Party)
    (id : String) : lookup ((q, spec, b) :: kept) p id = if q = p ∧ spec = id then some b else lookup kept p id := by
  simp only [lookup, List.find?_cons]
  by_cases h : q = p ∧ spec = id
  · obtain ⟨rfl, rfl⟩ := h; simp
  · have : (q == p && spec == id) = false := by
      simp only [Bool.and_eq_false_iff, beq_eq_false_iff_ne]; tauto
    simp [this, h]

section LMoves

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

theorem passes_of_not_real {a : Move} (h : real a = false) (hf : ∀ n, a ≠ .flip n) : passes a = true := by
  rcases a with _ | _ | _ | n | _ | _ <;> simp_all [real, passes]

variable {specs pp x k device} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩)
include hk in
theorem k_lt : k < (entries specs pp x).length := by
  by_contra hc
  rw [List.getElem?_eq_none (by omega)] at hk
  cases hk

end LMoves

section Replay

/-- What the prover's device stores after the entry's message `e` where the prover against entry `k`'s plan is `p`. -/
def keptOf (p : Plan) (e : Entry) (kept : List (Party × String × ByteArray)) : List (Party × String × ByteArray) :=
  match p.kind, p.turn.move with
  | .forward, .send _ _ _ _ spec _ true => if e.sender = .prover then (.prover, spec, e.bytes) :: kept else kept
  | _, _ => kept

/-- The entry the list's log gets for the entry's message `e`: `e` inside entry `k` where the prover holds it, and
else a message of entry `k`'s verifier to no one at `e`'s time. -/
def entryOf (k : Nat) (e : Entry) : Entry :=
  if e.sender = .prover ∨ Party.prover ∈ e.receivers then { e with run := k :: e.run } else ⟨[k], 0, .verifier, [], .empty, e.time⟩

/-- **The list's run the prover against entry `k` rebuilds** where the entry's run pushed `e`. -/
theorem entryStep_push (device : Party → Nat → Device) (k : Nat) (τ σS σ' : State) (p : Plan) (e : Entry)
    (hRS : σ'.run.log = σS.run.log.push e) (hw : σ'.run.waits = σS.run.waits)
    (he : e.time = σS.run.log.size + σS.run.waits) :
    let R := entryStep k τ p (seenAt device σS) (seenAt device σ')
    R.log = τ.run.log.push (entryOf k e) ∧ R.waits = τ.run.waits ∧ R.kept = keptOf p e τ.run.kept := by
  intro R
  have hheld : (seenAt device σ').held =
      if e.sender == .prover || e.receivers.contains .prover then
        (seenAt device σS).held.push { e with time := (device .prover e.time).now }
      else (seenAt device σS).held := by
    simp only [seenAt, interaction.holds, Log.of, hRS, Array.filter_push]
    split <;> simp
  have ht : (seenAt device σS).messages + (seenAt device σS).waits = e.time := by simp [seenAt, he]
  by_cases hp : e.sender = .prover ∨ Party.prover ∈ e.receivers
  · have hb : (e.sender == .prover || e.receivers.contains .prover) = true := by
      rcases hp with hp | hp <;> simp [hp]
    simp only [R, entryStep, ht, hheld, hb, ite_true, Array.size_push, Array.back?_push]
    refine ⟨by simp [entryOf, hp], trivial, ?_⟩
    simp only [keptOf]
    rfl
  · have hb : (e.sender == .prover || e.receivers.contains .prover) = false := by
      simp only [not_or] at hp; simp [hp.1, hp.2]
    simp only [R, entryStep, ht, hheld, hb, Bool.false_eq_true, ite_false, Nat.ne_add_one]
    refine ⟨by simp [entryOf, hp], trivial, ?_⟩
    simp only [not_or] at hp
    simp only [keptOf]
    split <;> simp_all

end Replay

section Next

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

/-- The list game's state after a step at `σ` in which the list prover's turn was `turn`, the run went on as `R`
and the list prover's device flipped `coins`. -/
def nextOf (σ : State) (turn : Turn) (R : Run) (coins : ByteArray) : State :=
  ⟨R, fun t q => if t = σ.run.log.size + σ.run.waits then turn.arrival q else σ.arrival t q,
    seenAt device σ :: σ.seen, coins⟩

theorem sendAt_count (σ τ : State) (h : σ.run.log.size + σ.run.waits = τ.run.log.size + τ.run.waits) (turn : Turn) :
    sendAt device σ turn = sendAt device τ turn := by
  funext q spec pg bytes
  cases pg <;> simp [sendAt, h]

theorem keptOf_not_prover (p : Plan) (e : Entry) (kept : List (Party × String × ByteArray)) (h : e.sender ≠ .prover) :
    keptOf p e kept = kept := by
  unfold keptOf
  split <;> simp_all

/-- The prover's message to no one, where the step makes it and goes on, is pushed and stored nowhere. -/
theorem step_junk {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (hp : pickOf first ms = some (.prover, junk))
    (h : step send first ms run = .inr R) :
    ∃ e : Entry, R.log = run.log.push e ∧ e.sender = .prover ∧ e.receivers = [] ∧ R.waits = run.waits ∧
      R.kept = run.kept := by
  unfold step at h
  rw [hp] at h
  dsimp only [junk] at h
  cases hs : send .prover "" none .empty with
  | error _ => rw [hs] at h; cases h
  | ok sent =>
    rw [hs] at h
    simp only [Sum.inr.injEq] at h
    subst h
    exact ⟨_, rfl, rfl, rfl, rfl, by simp⟩

/-- Where no party moves and one waits, the step is a wait. -/
theorem step_none {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (hp : pickOf first ms = none) (h : step send first ms run = .inr R) :
    R.log = run.log ∧ R.waits = run.waits + 1 ∧ R.kept = run.kept := by
  unfold step at h
  rw [hp] at h
  simp only at h
  split at h
  · simp only [Sum.inr.injEq] at h; subst h; simp
  · cases h

end Next

end Core.Spec.ListSim
