import Proofs.Flock.Argument.Spot.Heard
import security.Proofs.Protocols.SPOTExecution

/-!
# What ONE accepted replay of Core's SPOT establishes of Flock's run

Statements about ONE execution. Core's two-stage SPOT (`Rounds.spot`) with `moves` for every request, replayed on a
transcript whose part after the three stage messages is what Core's run of a profile's graph against one strategy
writes (`heard`): if the replay returns the verdict one and the two challenges select one child, the request for that
child was encoded, and Flock's numbered run for it is accepted.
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

/-- **ONE transcript: an accepted replay of Core's SPOT that selects one child runs its request first.** If Core's
replay of `spot` (no batching) returns the verdict one, the declaration's design is the table `s`, the two challenge
messages decode to `a` and `r`, and those select the one child `j`, then the request of `j` was encoded as some `q`,
and the first argument's replay on `q` returns the verdict one on the transcript after the three stage messages. -/
theorem spot_single {p v : Rounds.Party} {I : Rounds.Inputs} {s : SPOT.Table A R B} {witness : I p Wit}
    {first second : I v Message × ℕ} {width : ℕ} {commit : Wit → A → List B → Option Message}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    {argument : Fin n → Rounds.Interaction I p v (Fin 1) (Fin 1)}
    {d x t y : Message} {ts : Rounds.Normalize.Transcript I v} {a : A} {r : R} {j : s.Child}
    (fixed : design d = some s.sampler) (first_read : decode₁ x = some a) (second_read : decode₂ y = some r)
    (single : s.selected (a, r) = [j])
    (yes : (replay (spot witness first second width commit design decode₁ decode₂ encode n argument none)
      (fun _ => d)).run ((some first, x) :: (none, t) :: (some second, y) :: ts) = some (fun _ => [true], [])) :
    ∃ (pos : 0 < n) (q : Message) (rest : Rounds.Normalize.Transcript I v),
      encode d t a j.1 j.2.val = some q ∧
        (replay (argument ⟨0, pos⟩) (fun _ => q)).run ts = some (fun _ => [true], rest) := by
  obtain ⟨qs, asked, fits, cut, start, -, steps⟩ := spot_calls yes
  obtain ⟨q, encoded, rfl⟩ := requests_single fixed first_read second_read single asked
  have pos : 0 < n := fits
  have step := steps ⟨0, pos⟩
  simp only [List.getElem?_cons_zero] at step
  exact ⟨pos, q, _, encoded, start ▸ step⟩

/-- What ties Core's request `q` to a Flock setting: the setting has the turns every request has, and `check` on `q`
decides as the profile's decision for the setting does. -/
structure Reads (o : Verity.Flock.Argument.Ops) (s : Setting) (turns : List Turn) (check : List Message → Bool)
    (q : Message) : Prop where
  turns_eq : s.schedule.turns = turns
  decides : ∀ ms, check (q :: ms) = true → (decisionWith o s ms).isOk = true

/-- **ONE execution: an accepted replay of Core's SPOT over `moves` is an accepted run of Flock.** Core's replay of
`spot` with `moves` for every request returns the verdict one on the three stage messages followed by the transcript
of Core's run of a profile's graph against `σ` on the coins `φ` and `ω`; the challenges select the one child `j`; the
request of `j`, however it is encoded, is read as the setting `st` (`Reads`). Then the numbered run of the profile for
`st` against the reply `σ` ends with the verdict one. Nothing is assumed of `σ`. -/
theorem accepted_of_spot {s : SPOT.Table A R B} {witness : Ask "prover" Wit}
    {first second : Ask "verifier" Message × ℕ} {width : ℕ} {commit : Wit → A → List B → Option Message}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    {widths : ℕ → ℕ} {turns : List Turn} {check : List Message → Bool}
    {d x t y : Message} {a : A} {r : R} {j : s.Child}
    (o : Verity.Flock.Argument.Ops) (st : Setting) (φ : Message) (σ : Strategy) (ω : Live st)
    (fixed : design d = some s.sampler) (first_read : decode₁ x = some a) (second_read : decode₂ y = some r)
    (single : s.selected (a, r) = [j])
    (reads : ∀ q, encode d t a j.1 j.2.val = some q → Reads o st turns check q)
    (yes : (replay (spot witness first second width commit design decode₁ decode₂ encode n
        (fun _ => moves widths turns check) none) (fun _ => d)).run
      ((some first, x) :: (none, t) :: (some second, y) :: heard o st φ σ ω) = some (fun _ => [true], [])) :
    Accepted st (runAtWith o st φ (numbered (remembered turns σ)) ω) := by
  obtain ⟨-, q, rest, encoded, ran⟩ := spot_single fixed first_read second_read single yes
  obtain ⟨turns_eq, decides⟩ := reads q encoded
  subst turns_eq
  exact accepted_of_replay o st widths check φ σ ω q decides ran

end FlockArgument.Spot
