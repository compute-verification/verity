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

theorem build_rand (S : Spec) (pp : S.Params) (x : S.Statement) (held : Log) (d : Device)
    (r : Nat → Option ByteArray) (h : ∀ n, build S pp .verifier x () held { d with randomness := fun _ => none } ≠ .flip n) :
    build S pp .verifier x () held { d with randomness := r } =
      build S pp .verifier x () held { d with randomness := fun _ => none } :=
  walk_randomness' d r _ _ _ _ _ _ h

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

theorem forall₂_push {k : Nat} {l l' : Log} {e e' : Entry} (h : List.Forall₂ (Same k) l.toList l'.toList)
    (he : Same k e e') : List.Forall₂ (Same k) (l.push e).toList (l'.push e').toList := by
  simp only [Array.toList_push]
  exact List.rel_append h (.cons he .nil)

theorem lookup_agree_cons {uses : String → Prop} {kept kept' : List (Party × String × ByteArray)}
    (h : ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup kept p id = lookup kept' p id) (x : Party × String × ByteArray) :
    ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup (x :: kept) p id = lookup (x :: kept') p id := by
  intro p id hp
  obtain ⟨q, spec, b⟩ := x
  rw [lookup_cons, lookup_cons]
  split
  · rfl
  · exact h p id hp

/-- **A step on two runs that agree** but for what entry `k`'s verifier does not show the prover makes the same move
on both, and the runs it goes on with agree. -/
theorem step_agree {k : Nat} {uses : String → Prop} {send : Party → String → Option String → ByteArray → Flock.V ByteArray}
    {first : Bool} {ms : List (Party × Move)} {τr σr R : Run}
    (hlog : List.Forall₂ (Same k) τr.log.toList σr.log.toList) (hw : τr.waits = σr.waits)
    (hkp : ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup τr.kept p id = lookup σr.kept p id)
    (h : step send first ms σr = .inr R) :
    ∃ R', step send first ms τr = .inr R' ∧ List.Forall₂ (Same k) R'.log.toList R.log.toList ∧ R'.waits = R.waits ∧
      ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup R'.kept p id = lookup R.kept p id := by
  have hsz := forall₂_size hlog
  unfold step at h ⊢
  rcases hpk : pickOf first ms with _ | ⟨q, mv⟩
  · rw [hpk] at h
    simp only at h ⊢
    split at h
    · rename_i hwt
      simp only [Sum.inr.injEq] at h
      subst h
      exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
    · cases h
  · rw [hpk] at h
    rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | ⟨run, place, result⟩ | ⟨run, place, reason⟩ | _ | _ | _
    · dsimp only at h ⊢
      cases hs : send q spec pg bytes with
      | error e => rw [hs] at h; cases h
      | ok sent =>
        rw [hs] at h
        simp only [Sum.inr.injEq] at h
        subst h
        refine ⟨_, rfl, forall₂_push hlog (.inl (by simp [hsz, hw])), hw, ?_⟩
        cases kp
        · exact hkp
        · exact lookup_agree_cons hkp _
    · cases q with
      | verifier =>
        dsimp only at h ⊢
        cases run with
        | nil => simp at h
        | cons j r =>
          simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h ⊢
          subst h
          exact ⟨_, rfl, forall₂_push hlog (.inl (by simp [hsz, hw])), hw, hkp⟩
      | prover => cases h
      | attester n => cases h
    · cases h
    · simp only at h ⊢
      split at h
      · rename_i hwt
        simp only [Sum.inr.injEq] at h; subst h
        exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
      · cases h
    · simp only at h ⊢
      split at h
      · rename_i hwt
        simp only [Sum.inr.injEq] at h; subst h
        exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
      · cases h
    · simp only at h ⊢
      split at h
      · rename_i hwt
        simp only [Sum.inr.injEq] at h; subst h
        exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
      · cases h

/-- **A step that makes no move inside entry `k`** leaves entry `k`'s run and what the verifier stores under an id
entry `k` uses, and counts one message or wait. -/
theorem step_out {k : Nat} {uses : String → Prop} {send : Party → String → Option String → ByteArray → Flock.V ByteArray}
    {first : Bool} {ms : List (Party × Move)} {run R : Run}
    (hp : ∀ q mv, pickOf first ms = some (q, mv) → inEntry k mv = false ∧
      ∀ run' place rs bytes spec pg, q = .verifier → mv = .send run' place rs bytes spec pg true → ¬ uses spec)
    (h : step send first ms run = .inr R) :
    R.log.size + R.waits = run.log.size + run.waits + 1 ∧ Log.inside R.log k = Log.inside run.log k ∧
      ∀ id, uses id → lookup R.kept .verifier id = lookup run.kept .verifier id := by
  unfold step at h
  rcases hpk : pickOf first ms with _ | ⟨q, mv⟩
  · rw [hpk] at h
    simp only at h
    split at h
    · simp only [Sum.inr.injEq] at h; subst h; simp; omega
    · cases h
  · rw [hpk] at h
    obtain ⟨hin, hkp⟩ := hp q mv hpk
    rcases mv with ⟨run', place, rs, bytes, spec, pg, kp⟩ | ⟨run', place, result⟩ | ⟨run', place, reason⟩ | _ | _ | _
    · dsimp only at h
      cases hs : send q spec pg bytes with
      | error e => rw [hs] at h; cases h
      | ok sent =>
        rw [hs] at h
        simp only [Sum.inr.injEq] at h
        subst h
        have hh : run'.head? ≠ some k := by
          cases run' with
          | nil => simp
          | cons j r => simpa [inEntry] using hin
        refine ⟨by simp; omega, inside_push_out _ _ _ hh, fun id hu => ?_⟩
        cases kp
        · rfl
        · simp only [ite_true]
          rw [lookup_cons]
          split
          · rename_i hq
            obtain ⟨rfl, rfl⟩ := hq
            exact absurd hu (hkp run' place rs bytes spec pg rfl rfl)
          · rfl
    · cases q with
      | verifier =>
        dsimp only at h
        cases run' with
        | nil => simp at h
        | cons j r =>
          simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h
          subst h
          have hh : (j :: r).head? ≠ some k := by simpa [inEntry] using hin
          exact ⟨by simp; omega, inside_push_out _ _ _ hh, fun _ _ => rfl⟩
      | prover => cases h
      | attester n => cases h
    · cases h
    · exact absurd (pickOf_real hpk) (by simp [real])
    · exact absurd (pickOf_real hpk) (by simp [real])
    · exact absurd (pickOf_real hpk) (by simp [real])

section LMoves

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

/-- Entry `k`'s verifier's move at `σ` in the entry's game with the randomness `r`. -/
abbrev entryV (S : Spec) (ppS : S.Params) (xS : S.Statement) (σ : State) (r : Nat → Option ByteArray) : Move :=
  build S ppS .verifier xS () (holdsAt device σ .verifier) (deviceAt device σ .verifier r)

theorem entryV_rand (S : Spec) (ppS : S.Params) (xS : S.Statement) (σ : State) (r : Nat → Option ByteArray)
    (h : ∀ n, entryV device S ppS xS σ (fun _ => none) ≠ .flip n) :
    entryV device S ppS xS σ r = entryV device S ppS xS σ fun _ => none := by
  exact build_rand _ _ _ _ (deviceAt device σ .verifier fun _ => none) r h

theorem passes_of_not_real {a : Move} (h : real a = false) (hf : ∀ n, a ≠ .flip n) : passes a = true := by
  rcases a with _ | _ | _ | n | _ | _ <;> simp_all [real, passes]

variable {specs pp x k device} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {P : Prover} {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
include hk hv h

omit hv h in
theorem k_lt : k < (entries specs pp x).length := by
  by_contra hc
  rw [List.getElem?_eq_none (by omega)] at hk
  cases hk

end LMoves

section Kinds

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover)

/-- The list verifier's randomness as the prover against entry `k` has it, where its plan is `p` and its device then
flipped `c`. -/
def rF (p : Plan) (c : ByteArray) : Nat → Option ByteArray := fun n => if n = p.need then some (front c p.need) else none

/-- **The coins the two games share**: where entry `k`'s verifier flips and the list verifier moves in no entry before
`k`, the list verifier's randomness is entry `k`'s verifier's, `ρS`; else it is what the prover against entry `k` is
flipped, `c`. -/
def listCoins (S : Spec) (ppS : S.Params) (xS : S.Statement) (σL σS : State) (ρS : Nat → Option ByteArray)
    (c : ByteArray) : Nat → Option ByteArray :=
  match entryV device S ppS xS σS (fun _ => none) with
  | .flip _ => if below specs pp x k device σL = false then ρS else rF (plan specs pp x k device P σL) c
  | _ => rF (plan specs pp x k device P σL) c

theorem kind_forward (σ : State) (hpk : (plan specs pp x k device P σ).kind = .forward) :
    real (plan specs pp x k device P σ).turn.move = true ∧ inEntry k (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨ below specs pp x k device σ = false) := by
  simp only [plan] at hpk ⊢
  split at hpk
  · rename_i hc; simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hc; exact ⟨hc.1.1, hc.1.2, hc.2⟩
  · split at hpk <;> cases hpk

theorem kind_junk (σ : State) (hpk : (plan specs pp x k device P σ).kind = .junk) :
    ¬ (real (plan specs pp x k device P σ).turn.move = true ∧ inEntry k (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨ below specs pp x k device σ = false)) ∧
    (below specs pp x k device σ = true ∨ (real (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨ beats k (plan specs pp x k device P σ).turn.move = true))) := by
  simp only [plan] at hpk ⊢
  split at hpk
  · cases hpk
  · rename_i hc
    split at hpk
    · rename_i hc'
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hc hc'
      exact ⟨fun ⟨a, b, c⟩ => hc ⟨⟨a, b⟩, c⟩, hc'⟩
    · cases hpk

theorem kind_low (σ : State) (hpk : (plan specs pp x k device P σ).kind = .low) :
    below specs pp x k device σ = false ∧
      (real (plan specs pp x k device P σ).turn.move = true →
        inEntry k (plan specs pp x k device P σ).turn.move = false ∧ (plan specs pp x k device P σ).turn.first = false ∧
          beats k (plan specs pp x k device P σ).turn.move = false) := by
  simp only [plan] at hpk ⊢
  split at hpk
  · cases hpk
  · rename_i hc
    split at hpk
    · cases hpk
    · rename_i hc'
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', not_or, not_and] at hc hc'
      refine ⟨by simpa using hc'.1, fun hr => ?_⟩
      have h1 := hc'.2 hr
      simp only [Bool.not_eq_true] at h1
      refine ⟨?_, h1.1, h1.2⟩
      by_contra hin
      simp only [Bool.not_eq_false] at hin
      exact (hc ⟨hr, hin⟩).2 (by simpa using hc'.1)

end Kinds

section KPicks

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
  (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b)
  (ρS : Nat → Option ByteArray) (hρS : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρS n).isSome)
  (c : ByteArray)

include hρS in
theorem coins_eq (hb : below specs pp x k device σL = false) :
    entryV device S ppS xS σS (listCoins specs pp x k device P S ppS xS σL σS ρS c) =
      entryV device S ppS xS σS ρS := by
  by_cases hf : ∃ n, entryV device S ppS xS σS (fun _ => none) = .flip n
  · obtain ⟨n, hn⟩ := hf
    simp only [listCoins, hn, hb, ite_true]
  · push_neg at hf
    rw [entryV_rand device S ppS xS σS (listCoins specs pp x k device P S ppS xS σL σS ρS c) hf,
      entryV_rand device S ppS xS σS ρS hf]

end KPicks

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

/-- **The rebuilt list state agrees with the list game's next one** where their runs agree. -/
theorem agree_next {uses : String → Prop} {τ σL : State} (hA : Agree k uses τ σL) (p : Plan) (prev now : Seen) (RL : Run)
    (hlog : List.Forall₂ (Same k) (advance specs pp x k device τ p prev now).run.log.toList RL.log.toList)
    (hw : (advance specs pp x k device τ p prev now).run.waits = RL.waits)
    (hkp : ∀ q id, ¬ (q = .verifier ∧ uses id) →
      lookup (advance specs pp x k device τ p prev now).run.kept q id = lookup RL.kept q id) :
    Agree k uses (advance specs pp x k device τ p prev now)
      (nextOf device σL p.turn RL (back now.coins p.need p.turn.flip)) where
  log := hlog
  waits := hw
  kept := hkp
  arrival := by
    funext t q
    simp only [advance, nextOf, forall₂_size hA.log, hA.waits, hA.arrival]
  seen := by simp only [advance, nextOf, seenAt_agree device hA, hA.seen]
  coins := rfl

theorem advance_run_ran (σ : State) (p : Plan) (prev now : Seen)
    (hran : now.messages = prev.messages + 1 ∧ p.kind ≠ .junk) :
    (advance specs pp x k device σ p prev now).run = entryStep k σ p prev now := by
  simp only [advance, hran, ne_eq, not_false_eq_true, and_self, ite_true]

theorem advance_run_list (σ : State) (p : Plan) (prev now : Seen)
    (hran : ¬ (now.messages = prev.messages + 1 ∧ p.kind ≠ .junk)) :
    (advance specs pp x k device σ p prev now).run =
      match listStep specs pp x k device σ p.turn (rF p now.coins) with
      | .inl run | .inr run => run := by
  simp only [advance, hran, ite_false]
  rfl

theorem sendAt_turnOf (device : Party → Nat → Device) (σS σL : State) (p : Plan)
    (h : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits) :
    sendAt device σS (turnOf p) = sendAt device σL p.turn := by
  funext q spec pg bytes
  cases pg <;> simp [sendAt, turnOf, h]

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

theorem replay_cons (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (device : Party → Nat → Device) (P : Prover) (now prev : Seen) (rest : List Seen) :
    replay specs pp x k device P (now :: prev :: rest) =
      advance specs pp x k device (replay specs pp x k device P (prev :: rest))
        (plan specs pp x k device P (replay specs pp x k device P (prev :: rest))) prev now := rfl

end Next

section RelNext

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)

include h hdisj

/-- **The simulation goes on where both steps make the same move**, the entry's inside entry `k` of the list's. -/
theorem rel_next_same (q : Party) (mv : Move) (hq : q = .verifier ∨ q = .prover)
    (hkind : (plan specs pp x k device P σL).kind ≠ .junk)
    (hpq : q = .prover → (plan specs pp x k device P σL).kind = .forward ∧
      (plan specs pp x k device P σL).turn.move = mv.under k)
    (hvq : q = .verifier → ∀ run place rs bytes spec pg kp, mv = .send run place rs bytes spec pg kp → Uses S ppS xS spec)
    (RS RL : Run) (e : Entry) (hRS : RS.log = σS.run.log.push e)
    (hRL : RL.log = σL.run.log.push { e with run := k :: e.run }) (hwS : RS.waits = σS.run.waits)
    (hwL : RL.waits = σL.run.waits) (hes : e.sender = q) (het : e.time = σS.run.log.size + σS.run.waits)
    (hkS : RS.kept = keptMv q mv e σS.run.kept) (hkL : RL.kept = keptMv q mv e σL.run.kept)
    (c : ByteArray) :
    Rel specs pp x k (Uses S ppS xS) device P
      (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) := by
  have hc := h.count
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [nextOf]
    rw [hRS, hRL, inside_push_in, shared_push, shared_push, h.shared]
  · simp only [nextOf, hRS, hRL, hwS, hwL, Array.size_push]
    omega
  · intro id hu
    simp only [nextOf]
    rw [hkS, hkL]
    unfold keptMv
    split
    · rw [lookup_cons, lookup_cons]
      split
      · rfl
      · exact h.kept id hu
    · exact h.kept id hu
  · intro t
    simp only [nextOf, turnOf]
    rw [hc]
    split
    · rfl
    · exact h.arrival t
  · show Agree k (Uses S ppS xS) (replay specs pp x k device P
      (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) :: seenAt device σS :: σS.seen)) _
    rw [replay_cons, plan_agree specs pp x k device P h.replay hdisj]
    have hran : (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).messages =
        (seenAt device σS).messages + 1 ∧ (plan specs pp x k device P σL).kind ≠ .junk :=
      ⟨by simp [seenAt, nextOf, hRS], hkind⟩
    obtain ⟨hl, hw, hk⟩ := entryStep_push device k (replay specs pp x k device P (seenAt device σS :: σS.seen)) σS
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) (plan specs pp x k device P σL) e hRS hwS het
    refine agree_next specs pp x k device h.replay _ _ _ RL ?_ ?_ ?_
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hl, hRL]
      refine forall₂_push h.replay.log ?_
      unfold entryOf
      split
      · exact .inl rfl
      · rename_i hnp
        simp only [not_or] at hnp
        have hqv : q = .verifier := by
          rcases hq with hq | hq
          · exact hq
          · exact absurd (hes.trans hq) hnp.1
        refine .inr ⟨⟨rfl, rfl, by simp⟩, ⟨rfl, hes.trans hqv, hnp.2⟩, het.symm ▸ rfl⟩
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hw, hwL]; exact h.replay.waits
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hk]
      intro q' id hq'
      rcases hq with rfl | rfl
      · rw [keptOf_not_prover _ _ _ (by rw [hes]; decide), hkL]
        unfold keptMv
        split
        · rename_i run place rs bytes spec pg
          rw [lookup_cons]
          split
          · rename_i hc'
            obtain ⟨rfl, rfl⟩ := hc'
            exact absurd ⟨rfl, hvq rfl run place rs bytes _ pg true rfl⟩ hq'
          · exact h.replay.kept q' id hq'
        · exact h.replay.kept q' id hq'
      · obtain ⟨hfw, hm⟩ := hpq rfl
        rw [hkL]
        unfold keptOf keptMv
        rw [hfw, hm]
        rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | _ | _ | _ | _ | _
        · cases kp
          · exact h.replay.kept q' id hq'
          · simp only [Move.under, hes, ite_true]
            exact lookup_agree_cons h.replay.kept _ q' id hq'
        all_goals exact h.replay.kept q' id hq'

/-- **The simulation goes on where the entry's step is its own** (the prover's message to no one, or a wait) and the
list's makes no move inside entry `k`, the one the rebuilt list's step makes. -/
theorem rel_next_out (RS RL : Run) (c : ByteArray)
    (hJ : (plan specs pp x k device P σL).kind = .junk ∨ RS.log = σS.run.log)
    (hS : (∃ e : Entry, RS.log = σS.run.log.push e ∧ e.sender = .prover ∧ e.receivers = [] ∧
        RS.waits = σS.run.waits ∧ RS.kept = σS.run.kept) ∨
      (RS.log = σS.run.log ∧ RS.waits = σS.run.waits + 1 ∧ RS.kept = σS.run.kept))
    (hRL : step (sendAt device σL (plan specs pp x k device P σL).turn) (plan specs pp x k device P σL).turn.first
      [(.verifier, verifierMove specs pp x k device σL (rF (plan specs pp x k device P σL) c) (.wait none [])),
        (.prover, (plan specs pp x k device P σL).turn.move)] σL.run = .inr RL)
    (hout : RL.log.size + RL.waits = σL.run.log.size + σL.run.waits + 1 ∧ Log.inside RL.log k = Log.inside σL.run.log k ∧
      ∀ id, Uses S ppS xS id → lookup RL.kept .verifier id = lookup σL.run.kept .verifier id) :
    Rel specs pp x k (Uses S ppS xS) device P
      (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) := by
  have hc := h.count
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
  · intro id hu
    simp only [nextOf]
    rw [hsS.2.2, hkL id hu]
    exact h.kept id hu
  · intro t
    simp only [nextOf, turnOf]
    rw [hc]
    split
    · rfl
    · exact h.arrival t
  · show Agree k (Uses S ppS xS) (replay specs pp x k device P
      (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) :: seenAt device σS :: σS.seen)) _
    rw [replay_cons, plan_agree specs pp x k device P h.replay hdisj]
    have hran : ¬ ((seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).messages =
        (seenAt device σS).messages + 1 ∧ (plan specs pp x k device P σL).kind ≠ .junk) := by
      rintro ⟨hm, hk⟩
      rcases hJ with hJ | hJ
      · exact hk hJ
      · simp [seenAt, nextOf, hJ] at hm
    have hsend := sendAt_count device (replay specs pp x k device P (seenAt device σS :: σS.seen)) σL
      (by rw [forall₂_size h.replay.log, h.replay.waits]) (plan specs pp x k device P σL).turn
    have hvm := verifierMove_agree specs pp x k device h.replay hdisj (rF (plan specs pp x k device P σL) c)
      (.wait none [])
    obtain ⟨R', hR', hl, hw, hk⟩ := step_agree h.replay.log h.replay.waits h.replay.kept hRL
    have hrun : (advance specs pp x k device (replay specs pp x k device P (seenAt device σS :: σS.seen))
        (plan specs pp x k device P σL) (seenAt device σS)
        (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c))).run = R' := by
      rw [advance_run_list specs pp x k device _ _ _ _ hran]
      have : listStep specs pp x k device (replay specs pp x k device P (seenAt device σS :: σS.seen))
          (plan specs pp x k device P σL).turn
          (rF (plan specs pp x k device P σL)
            (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).coins) = .inr R' := by
        simp only [listStep]
        rw [show (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).coins = c from rfl,
          hvm, hsend]
        exact hR'
      rw [this]
    refine agree_next specs pp x k device h.replay _ _ _ RL ?_ ?_ ?_
    · rw [hrun]; exact hl
    · rw [hrun]; exact hw
    · rw [hrun]; exact hk

end RelNext

end Core.Spec.ListSim
