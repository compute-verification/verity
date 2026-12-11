module

public import Proofs.Properties.Spec.AllWithKinds

/-!
# A list's soundness from an entry's where entries have attesters: what the prover against entry `k` can tell

Two states of the list's game that agree (`Agree`) give the prover against entry `k` the same view and plan
(`plan_agree`), and a step on both makes the same move and leaves them agreeing (`step_agree`). A step that makes no
move inside entry `k` leaves entry `k`'s run and what its honest parties store under its ids (`step_out`).
-/

@[expose] public section

namespace Core.Spec.AllWith

open Verity AllSim Properties.Spec.Loop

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

theorem forall₂_push {k : Nat} {l l' : Log} {e e' : Entry} (h : List.Forall₂ (Same k) l.toList l'.toList)
    (he : Same k e e') : List.Forall₂ (Same k) (l.push e).toList (l'.push e').toList := by
  simp only [Array.toList_push]
  exact List.rel_append h (.cons he .nil)

section View

variable (device : Party → Nat → Capabilities) {k : Nat} {inK : Party → Prop} {uses : String → Prop} {τ σ : State}
  (h : Agree k inK uses τ σ)

include h in
theorem seenAt_agree (hP : ¬ inK .prover) : seenAt device τ = seenAt device σ := by
  have hk : ∀ id, lookup τ.run.kept .prover id = lookup σ.run.kept .prover id :=
    fun id => h.kept .prover id fun ⟨hp, _⟩ => hP hp
  simp only [seenAt, interaction.holds, forall₂_of_prover h.log, forall₂_size h.log, h.waits, h.coins]
  congr 1
  funext id
  exact hk id

include h in
theorem entryMoveOf_agree (q : Party) (E : (S : Spec) × S.Params × S.Statement) (o : String → ByteArray) {j : Nat}
    (hj : j ≠ k) (hE : ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i) (r : Nat → Option ByteArray) :
    entryMoveOf q E o j (holdsAt device τ q) (deviceAt device τ q r) =
      entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q r) := by
  unfold entryMoveOf
  split
  · have hheld : (holdsAt device τ q).inside j = (holdsAt device σ q).inside j := by
      unfold holdsAt
      rw [inside_map, inside_map, of_inside, of_inside, forall₂_inside hj h.log, h.arrival]
    have hd : deviceAt device τ q r = { deviceAt device σ q r with
        kept := fun id => (lookup τ.run.kept q id).or ((device q (σ.run.log.size + σ.run.waits)).kept id) } := by
      simp only [deviceAt, forall₂_size h.log, h.waits, lookup]
    have hw : ∀ (g : q.Reads E.1.Input), (E.1.order E.2.1 E.2.2).walk q (deviceAt device τ q r) E.1.id E.1.parties g
        ((holdsAt device τ q).inside j) #[] none =
        (E.1.order E.2.1 E.2.2).walk q (deviceAt device σ q r) E.1.id E.1.parties g
        ((holdsAt device σ q).inside j) #[] none := by
      intro g
      rw [hheld, hd]
      refine walk_kept_of _ _ _ _ _ _ _ _ _ _ fun i hi => ?_
      simp only [deviceAt]
      rw [h.kept q i fun ⟨_, hu⟩ => hE i hi hu]
      rfl
    cases q with
    | prover => rfl
    | verifier => exact hw ()
    | attester n => exact hw (o n)
  · rfl

end View

section Plan

variable (specs : List Spec) (pp : (Spec.all specs).Params) (x : (Spec.all specs).Statement) (k : Nat)
  (device : Party → Nat → Capabilities) (P : Prover) {inK : Party → Prop} {uses : String → Prop} {τ σ : State}
  (h : Agree k inK uses τ σ)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ uses i)

include h hdisj

theorem movesOf_agree (q : Party) (o : String → ByteArray) (r : Nat → Option ByteArray) (mk : Move) :
    movesOf specs pp x k device q τ o r mk = movesOf specs pp x k device q σ o r mk := by
  simp only [movesOf]
  refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
  by_cases hj : j = k
  · simp [hj]
  · simp only [hj, ite_false, entryMoveOf_agree device h q E o hj (hdisj E j hE hj) r]

theorem partyMove_agree (q : Party) (o : String → ByteArray) (r : Nat → Option ByteArray) (mk : Move) :
    partyMove specs pp x k device q τ o r mk = partyMove specs pp x k device q σ o r mk := by
  simp only [partyMove, movesOf_agree specs pp x k device h hdisj]

theorem belowOf_agree (q : Party) (o : String → ByteArray) :
    belowOf specs pp x k device q τ o = belowOf specs pp x k device q σ o := by
  simp only [belowOf, movesOf_agree specs pp x k device h hdisj]

theorem needOf_agree (o : String → ByteArray) :
    needOf specs pp x k device τ o = needOf specs pp x k device σ o := by
  funext q
  simp only [needOf, partyMove_agree specs pp x k device h hdisj]

/-- **What the prover against entry `k` plans depends on what it can tell of the list's state.** -/
theorem plan_agree (hP : ¬ inK .prover) : plan specs pp x k device P τ = plan specs pp x k device P σ := by
  simp only [plan, seenAt_agree device h hP, h.seen, belowOf_agree specs pp x k device h hdisj,
    needOf_agree specs pp x k device h hdisj]

end Plan

theorem lookup_agree_cons {inK : Party → Prop} {uses : String → Prop} {kept kept' : List (Party × String × ByteArray)}
    (h : ∀ p id, ¬ (inK p ∧ uses id) → lookup kept p id = lookup kept' p id) (y : Party × String × ByteArray) :
    ∀ p id, ¬ (inK p ∧ uses id) → lookup (y :: kept) p id = lookup (y :: kept') p id := by
  intro p id hp
  obtain ⟨q, spec, b⟩ := y
  rw [lookup_cons, lookup_cons]
  split
  · rfl
  · exact h p id hp

/-- **A step on two runs that agree** but for what entry `k`'s honest parties do not show the prover makes the same
move on both, and the runs it goes on with agree. -/
theorem step_agree {k : Nat} {inK : Party → Prop} {uses : String → Prop}
    {send : Party → String → Option String → ByteArray → Flock.V ByteArray}
    {first : Bool} {ms : List (Party × Move)} {τr σr R : Run}
    (hlog : List.Forall₂ (Same k) τr.log.toList σr.log.toList) (hw : τr.waits = σr.waits)
    (hkp : ∀ p id, ¬ (inK p ∧ uses id) → lookup τr.kept p id = lookup σr.kept p id)
    (h : step send first ms σr = .inr R) :
    ∃ R', step send first ms τr = .inr R' ∧ List.Forall₂ (Same k) R'.log.toList R.log.toList ∧ R'.waits = R.waits ∧
      ∀ p id, ¬ (inK p ∧ uses id) → lookup R'.kept p id = lookup R.kept p id := by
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
    all_goals
      simp only at h ⊢
      split at h
      · rename_i hwt
        simp only [Sum.inr.injEq] at h; subst h
        exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
      · cases h

/-- **A step that makes no move inside entry `k`** leaves entry `k`'s run and what each party besides the prover
stores under an id entry `k` uses, and counts one message or wait. -/
theorem step_out {k : Nat} {uses : String → Prop} {send : Party → String → Option String → ByteArray → Flock.V ByteArray}
    {first : Bool} {ms : List (Party × Move)} {run R : Run}
    (hp : ∀ q mv, pickOf first ms = some (q, mv) → inEntry k mv = false ∧
      ∀ run' place rs bytes spec pg, q ≠ .prover → mv = .send run' place rs bytes spec pg true → ¬ uses spec)
    (h : step send first ms run = .inr R) :
    R.log.size + R.waits = run.log.size + run.waits + 1 ∧ Log.inside R.log k = Log.inside run.log k ∧
      ∀ q, q ≠ .prover → ∀ id, uses id → lookup R.kept q id = lookup run.kept q id := by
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
        refine ⟨by simp; omega, inside_push_out _ _ _ hh, fun q' hq' id hu => ?_⟩
        cases kp
        · rfl
        · simp only [ite_true]
          rw [lookup_cons]
          split
          · rename_i hq
            obtain ⟨rfl, rfl⟩ := hq
            exact absurd hu (hkp run' place rs bytes spec pg hq' rfl)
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
          exact ⟨by simp; omega, inside_push_out _ _ _ hh, fun _ _ _ _ => rfl⟩
      | prover => cases h
      | attester n => cases h
    · cases h
    · exact absurd (pickOf_real hpk) (by simp [real])
    · exact absurd (pickOf_real hpk) (by simp [real])
    · exact absurd (pickOf_real hpk) (by simp [real])

end Core.Spec.AllWith
