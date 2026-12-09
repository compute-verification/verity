module

public import Properties.Spec.Moved
public import Proofs.Properties.Spec.Accepted
public import Proofs.Properties.Spec.ListOne

/-!
# The verifier's entries of a run inside are its moves: the proofs

A turn of the game that goes on pushes the entry of the move it picks, its party's
(`Properties.Spec.Loop.step_inr_log`); where that party is the verifier, its move is `build` on what it holds
(`moveAt`), and the bit of a run inside has the bytes of its result (`step_inr_output`). A turn that ends pushes no entry
of a run inside (`step_inl_log'`). So every turn keeps each of the verifier's entries of a run inside its move
(`Core.Spec.prob_gameOf_eq_zero`), which is `moved`.
-/

@[expose] public section

namespace Core.Spec

open Properties.Spec.Loop

theorem step_inr_output {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} {path : Path} {place : Nat} {result : Flock.V Unit}
    (hp : pickOf first ms = some (.verifier, .output path place result)) (h : step send first ms run = .inr R) :
    R.log = run.log.push ⟨path, place, .verifier, [], if result.isOk then ACCEPT else REJECT,
      run.log.size + run.waits⟩ := by
  unfold step at h
  rw [hp] at h
  cases path with
  | nil => simp at h
  | cons j rest =>
    simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h
    subst h
    rfl

/-- A turn that ends the run leaves its log, or pushes the verifier's bit of the run itself. -/
theorem step_inl_log' {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inl R) :
    R.log = run.log ∨ ∃ e : Entry, e.run = [] ∧ R.log = run.log.push e := by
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
      exact .inr ⟨_, rfl, rfl⟩
    | cons _ _ => simp at h
  · cases h; exact .inl rfl
  · cases h; exact .inl rfl
  · split at h
    · cases h
    · cases h; exact .inl rfl

/-- Each of the verifier's entries of a run inside the log is its move. -/
def MovedAll (S : Spec) (pp : S.Params) (x : S.Statement) (log : Log) : Prop :=
  ∀ i (hi : i < log.size), log[i].sender = .verifier → log[i].run ≠ [] → MovedAt S pp x log i hi

theorem heldBefore_push (L : Log) (e : Entry) (i : Nat) (hi : i ≤ L.size) (τ : Entry → Nat) :
    heldBefore (L.push e) i τ = heldBefore L i τ := by
  unfold heldBefore
  rw [Array.extract_push_of_le hi]

theorem movedAll_push {S : Spec} {pp : S.Params} {x : S.Statement} {L : Log} {e : Entry} (hL : MovedAll S pp x L)
    (he : e.sender = .verifier → e.run ≠ [] → MovedAt S pp x (L.push e) L.size (by simp)) :
    MovedAll S pp x (L.push e) := by
  intro i hi hs hr
  rcases Nat.lt_or_ge i L.size with h | h
  · obtain ⟨d, τ, hm⟩ := hL i h (by simpa [Array.getElem_push_lt h] using hs)
      (by simpa [Array.getElem_push_lt h] using hr)
    refine ⟨d, τ, ?_⟩
    rw [heldBefore_push L e i h.le τ]
    simpa [Array.getElem_push_lt h] using hm
  · have hi' : i = L.size := by simp at hi; omega
    subst hi'
    have he' : (L.push e)[L.size] = e := by simp
    exact he (by simpa [he'] using hs) (by simpa [he'] using hr)

theorem moved : Moved := by
  intro S pp x device fuel
  refine (soundFor_iff S pp x device fuel _ 0).mpr fun P => le_of_eq ?_
  refine prob_gameOf_eq_zero S.parties (fun p given => build S pp p x given) device P
    (fun run => MovedAll S pp x run.log) _ (fun run hi h => h.2 hi) ?_ ?_ fuel {} (fun i hi => by simp at hi)
  · intro st turn r run hi h
    rcases ListSim.step_inr_log h with ⟨hl, -⟩ | ⟨q, mv, e, hp, hl, -, -, hq, hpush⟩
    · rw [hl]; exact hi
    · rw [hl]
      refine movedAll_push hi fun hs hr => ?_
      subst hq
      rw [hs] at hp
      obtain ⟨p, -, hpm⟩ := List.mem_map.mp (ListSim.pickOf_mem hp)
      simp only [Prod.mk.injEq] at hpm
      obtain ⟨rfl, hpm⟩ := hpm
      have hmv : build S pp .verifier x () (holdsAt device st .verifier)
          (deviceAt device st .verifier (r .verifier)) = mv := hpm
      have he : (st.run.log.push e)[st.run.log.size] = e := by simp
      have hheld : holdsAt device st .verifier =
          heldBefore (st.run.log.push e) st.run.log.size
            (fun e => (ListSim.stamp device st.arrival .verifier e).time) := by
        rw [heldBefore_push _ _ _ le_rfl, heldBefore, Array.extract_size, ListSim.holdsAt_eq]
        rfl
      refine ⟨deviceAt device st .verifier (r .verifier),
        fun e => (ListSim.stamp device st.arrival .verifier e).time, ?_⟩
      rw [← hheld, hmv, he]
      rcases hpush with ⟨rs, b, s, pg, kp, rfl⟩ | ⟨-, res, rfl⟩
      · exact .inl ⟨rs, b, s, pg, kp, rfl⟩
      · refine .inr ⟨res, rfl, ?_⟩
        have h2 := step_inr_output hp h
        rw [hl] at h2
        rw [Array.push_inj_right.mp h2]
  · rintro st turn r run hi h ⟨-, hn⟩
    apply hn
    rcases step_inl_log' h with hl | ⟨e, he, hl⟩
    · rw [hl]; exact hi
    · rw [hl]
      exact movedAll_push hi fun _ hr => absurd he hr

end Core.Spec
