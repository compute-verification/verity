module

public import Proofs.Constructions.Flock.Complete.Conditions
public import Proofs.Constructions.Flock.Play

/-!
# Completeness of Flock on Core's execution

`complete_of_fitted_play`: a probability over the live coins that Core's `play` of the session's graph, against the
honest prover, returns the verdict one.
-/

@[expose] public section

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open FlockComplete (Tape)
open Lean (Json)
open Rounds (Message Handler)
open Rounds.Execution (Strategy)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The honest prover as a function of the messages delivered to its turn, whose number is the turn's position. -/
def honestArgs (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × Tape) (xs : List Message) : Option Message :=
  match honestReply H s t w ρ xs.length ⟨"prover", [], .none, fun _ _ => none, false⟩ xs with
  | .ok y => y
  | .error _ => none

/-- **Completeness at the numbered run is completeness on Core's execution**, for any profile: against the prover `args`
that sends, from the messages delivered to its turn, what `honest` replies at the turn whose position is their number. -/
theorem RunCompleteWith.play {o : Verity.Flock.Argument.Ops} {Wit Tp : Type} {valid : Wit → Prop}
    {honest : Wit → Tp → Rounds.Reply Ask} {args : Wit → Tp → List Message → Option Message} {first : Message} {δ : ℝ}
    (h : RunCompleteWith o s valid honest first δ) (hargs : ∀ w ρ r xs, honest w ρ xs.length r xs = .ok (args w ρ xs))
    (w : Wit) (hw : valid w) (ρ : Tp) :
    1 - δ ≤ Claims.Pr (fun ω : Live s => (playAtWith o s first (Strategy.last (args w ρ)) ω).1 () = some [true]) := by
  have run := h w hw ρ
  unfold acceptsWith at run
  simpa only [playAtWith_accepted, acceptsWith, runAtWith_args o s first _ (hargs w ρ)] using run

/-- Completeness of Flock on Core's execution, over the live coins, on every witness that satisfies the statement and at
every tape. No assumption; `PlanAgrees` and `Served` are decidable. -/
theorem complete_of_fitted_play {p : Plain.Profile} {sample : Json} {s : Setting} (h : fitted p sample = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hserved : Served s) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          ∀ w : Claims.Flock.Wit, Traced t w → ∀ ρ : ByteArray × Tape,
            1 - 2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 ≤
              Claims.Pr (fun ω : Live s =>
                (playAt s first (Strategy.last (honestArgs sha512 s t w ρ)) ω).1 () = some [true])) := by
  obtain ⟨t, hs, hC⟩ := complete_of_fitted h hT hc hserved
  exact ⟨t, hs, fun ha first hfirst => RunCompleteWith.play (o := Plain.ops) (hC ha first hfirst) fun _ _ _ _ => rfl⟩

end FlockArgument
