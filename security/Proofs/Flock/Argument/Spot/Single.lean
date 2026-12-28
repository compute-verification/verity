import Proofs.Flock.Argument.Spot.BaseSound

/-!
# One request whose transcript is Core's run of Flock

The smallest `Session`: one request, no prefix, and the transcript Core's run of a profile's graph against one
`Strategy` writes. It shows what a `Session` asks of a transcript and that the run itself meets it.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security
open Rounds (Message)
open Rounds.Normalize (Transcript)
open Rounds.Execution (Strategy results)

theorem mapM_length {α β : Type} {f : α → Option β} : ∀ {l : List α} {ms : List β},
    l.mapM f = some ms → ms.length = l.length
  | [], ms, h => by simp at h; simp [h]
  | a :: l, ms, h => by
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
    obtain ⟨b, -, bs, rest, rfl⟩ := h
    simp [mapM_length rest]

/-- Two sequences of one message per turn with the same entries are the same sequence. -/
theorem entries_inj {widths : ℕ → ℕ} : ∀ {i : ℕ} {turns : List Turn} {ms ms' : List Message} {rest : Transcript Ask "verifier"},
    Fits widths i turns ms → ms'.length = turns.length → entries i turns ms' = entries i turns ms ++ rest → ms' = ms
  | _, [], [], ms', _, _, len, _ => List.eq_nil_of_length_eq_zero len
  | _, [], _ :: _, _, _, h, _, _ => nomatch h
  | _, _ :: _, [], _, _, h, _, _ => by cases ‹Turn› <;> exact nomatch h
  | _, _ :: _, _ :: _, [], _, _, len, _ => nomatch len
  | _, .reply :: _, m :: ms, m' :: ms', _, h, len, eq => by
    simp only [entries, List.cons_append, List.cons.injEq, Prod.mk.injEq, true_and] at eq
    rw [eq.1, entries_inj h.2 (by simpa using len) eq.2]
  | _, .coins _ :: _, m :: ms, m' :: ms', _, h, len, eq => by
    simp only [entries, List.cons_append, List.cons.injEq, Prod.mk.injEq, true_and] at eq
    rw [eq.1, entries_inj h.2 (by simpa using len) eq.2]

/-- The transcript of ONE run of a profile's graph against `σ`: one entry per turn when every message arrived, and
nothing when one is missing. -/
def heard (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) :
    Transcript Ask "verifier" :=
  match (List.range s.schedule.turns.length).mapM (fun k => (results (playAtWith o s first σ ω).2)[k]?.join) with
  | some ms => entries 0 s.schedule.turns ms
  | none => []

/-- **One request, read off Core's run.** With the coins the session's live coins and the transcript the run's, the
request is a `Session` whose count is the number of live coins on which the run returns the verdict one. -/
noncomputable def Session.single (o : Verity.Flock.Argument.Ops) (s : Setting) (widths : ℕ → ℕ)
    (check : List Message → Bool) (first : Message) (σ : Strategy) (q : Message)
    (reads : ∀ ms, check (q :: ms) = true → (decisionWith o s ms).isOk = true) (κ : ℕ)
    (rare : hits (every (Live s)) (fun ω => (playAtWith o s first σ ω).1 () = some [true]) ≤ κ) :
    Session o widths s.schedule.turns check (every (Live s)) (heard o s first σ) 0 q κ where
  s := s
  P := Unit
  prefixes := [()]
  join := fun _ ω => ω
  first := fun _ => first
  σ := fun _ => σ
  turns_eq := rfl
  reads := reads
  split := by simp
  generated := by
    intro _ ω ms rest part fits
    simp only [Nat.zero_mul, List.drop_zero, heard] at part
    cases all : (List.range s.schedule.turns.length).mapM
        (fun k => (results (playAtWith o s first σ ω).2)[k]?.join) with
    | some ms' =>
      rw [all] at part
      rw [entries_inj fits (by simpa using mapM_length all) part]
    | none =>
      rw [all] at part
      have empty : (entries 0 s.schedule.turns ms).length = 0 := by
        have := congrArg List.length part
        simp at this; omega
      rw [entries_length fits] at empty
      rw [List.eq_nil_of_length_eq_zero empty] at all
      simp at all
  rare := fun _ _ => rare

/-- **One request: Core's `BaseSound` with `δ` the count of accepting runs.** For one request whose transcript is
Core's run of the profile's graph against `σ`, at most `κ` of the live coins give a transcript Core's replay of `moves`
accepts, whatever the claim. -/
theorem baseSound_single (o : Verity.Flock.Argument.Ops) (s : Setting) (widths : ℕ → ℕ)
    (check : List Message → Bool) (first : Message) (σ : Strategy) (q : Message) (claim : Message → Prop)
    (reads : ∀ ms, check (q :: ms) = true → (decisionWith o s ms).isOk = true) (κ : ℕ)
    (rare : hits (every (Live s)) (fun ω => (playAtWith o s first σ ω).1 () = some [true]) ≤ κ) :
    BaseSound (fun _ : Fin 1 => moves widths s.schedule.turns check) claim [q] (every (Live s))
      (heard o s first σ) κ :=
  baseSound_moves o widths s.schedule.turns check claim [q] _ _ κ fun i q' asked _ => by
    have zero : i = ⟨0, by omega⟩ := Fin.ext (by omega)
    subst zero
    obtain rfl : q = q' := by simpa using asked
    exact ⟨κ, Session.single o s widths check first σ q reads κ rare, by simp [Session.single]⟩

end FlockArgument.Spot
