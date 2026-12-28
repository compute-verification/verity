import Proofs.Flock.Argument.Spot.Replay
import Proofs.Flock.Argument.Play

/-!
# The transcript Core's run of Flock's session writes

Statements about ONE execution. `heard` is the transcript of Core's run of a profile's graph against one `Strategy`:
one entry per turn when every message arrived, and nothing when one is missing. A complete sequence of messages the
profile's decision accepts is a verdict of one (`play_one`).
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

/-- **ONE run: a complete accepted sequence of messages is a verdict of one.** If every message of Core's run of a
profile's graph against `σ` arrived and the profile's decision accepts them, the run returns the verdict one. -/
theorem play_one (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) {ms : List Message}
    (arrived : (List.range s.schedule.turns.length).mapM
      (fun k => (results (playAtWith o s first σ ω).2)[k]?.join) = some ms)
    (ok : (decisionWith o s ms).isOk = true) :
    (playAtWith o s first σ ω).1 () = some [true] := by
  obtain ⟨ran, out⟩ := playAtWith_numbered o s first σ ω
  rw [out]
  unfold runAtWith protocolWith argument at ran
  rw [← interaction_length (turns := s.schedule.turns) [] 0] at ran arrived ⊢
  exact (Rounds.verdict_one_of (live_follows s _ first ω) ran).mpr ⟨ms, by simpa using arrived, ok⟩

end FlockArgument.Spot
