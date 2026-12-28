import Proofs.Flock.Argument.Spot.Heard
import security.Proofs.Protocols.SPOTExecution

/-!
# An accepted replay of Flock's session is an accepted run of Flock

Statements about ONE execution. `accepted_of_replay`: Core's replay of `moves` on the transcript of Core's run of a
profile's graph accepts only an accepted run. `requests_single`: the requests of Core's `spotRequests` at a pair of
challenges that selects one child. `Reads`: what ties a request to a Flock setting.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security
open Rounds (Message spot spotRequests packStatements)
open Rounds.Normalize (Transcript replay Calls spot_calls)
open Rounds.Execution (Strategy results)

/-- **ONE run: Core's replay of `moves` on the run's transcript accepts only an accepted run.** If Core's replay of
`moves` on the request `q` returns the verdict one on the transcript of Core's run of the profile's graph against `σ`,
and `check` on `q` decides as the profile's decision for `s` does, the numbered run of that profile against the reply
`σ` is in that graph ends with the verdict one. -/
theorem accepted_of_replay (o : Verity.Flock.Argument.Ops) (s : Setting) (widths : ℕ → ℕ)
    (check : List Message → Bool) (first : Message) (σ : Strategy) (ω : Live s) (q : Message)
    (reads : ∀ ms, check (q :: ms) = true → (decisionWith o s ms).isOk = true)
    {rest : Transcript Ask "verifier"}
    (ran : (replay (moves widths s.schedule.turns check) (fun _ => q)).run (heard o s first σ ω) =
      some (fun _ => [true], rest)) :
    Accepted s (runAtWith o s first (numbered (remembered s.schedule.turns σ)) ω) := by
  obtain ⟨ms, fits, part, ok⟩ := (replay_moves widths s.schedule.turns check q _ _).mp ran
  have arrived : (List.range s.schedule.turns.length).mapM
      (fun k => (results (playAtWith o s first σ ω).2)[k]?.join) = some ms := by
    unfold heard at part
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
  have one := play_one o s first σ ω arrived (reads ms ok)
  obtain ⟨numberedRun, out⟩ := playAtWith_numbered o s first σ ω
  exact ⟨_, numberedRun, by rw [← out]; exact one⟩

variable {A R B Wit : Type} {n : ℕ}

/-- **The requests of a pair of challenges that selects one child.** If the declaration's design is the table `s`, the
challenge messages decode to `a` and `r`, and those select the one child `j`, the requests Core prepares are the one
request encoded for `j`. -/
theorem requests_single {s : SPOT.Table A R B}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    {d x t y : Message} {a : A} {r : R} {j : s.Child}
    (fixed : design d = some s.sampler) (first_read : decode₁ x = some a) (second_read : decode₂ y = some r)
    (single : s.selected (a, r) = [j]) {qs : List Message}
    (asked : spotRequests design decode₁ decode₂ encode none d x t y = some qs) :
    ∃ q, encode d t a j.1 j.2.val = some q ∧ qs = [q] := by
  simp only [spotRequests, fixed, SPOT.Table.sampler, first_read, second_read] at asked
  change (s.design.statements a r (fun b k => encode d t a b k.val)).bind (packStatements none) = some qs at asked
  obtain ⟨ms, made, packed⟩ := Option.bind_eq_some_iff.mp asked
  cases packed
  have listed : s.design.statements a r (fun b k => encode d t a b k.val) =
      (encode d t a j.1 j.2.val).bind fun q => some [q] := by
    simp only [SPOT.SamplingDesign.statements, SPOT.Table.design, single]
    cases encoded : encode d t a j.1 j.2.val <;> simp [encoded]
  rw [listed] at made
  obtain ⟨q, encoded, same⟩ := Option.bind_eq_some_iff.mp made
  cases same
  exact ⟨q, encoded, rfl⟩

/-- What ties Core's request `q` to a Flock setting: the setting has the turns every request has, and `check` on `q`
decides as the profile's decision for the setting does. -/
structure Reads (o : Verity.Flock.Argument.Ops) (s : Setting) (turns : List Turn) (check : List Message → Bool)
    (q : Message) : Prop where
  turns_eq : s.schedule.turns = turns
  decides : ∀ ms, check (q :: ms) = true → (decisionWith o s ms).isOk = true

end FlockArgument.Spot
