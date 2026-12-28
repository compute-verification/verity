import Proofs.Flock.Argument.Complete.Conditions
import Proofs.Flock.Argument.Play

/-!
# Completeness of Flock on Core's execution

`complete_of_fitted` with the run taken from Core's `Rounds.Execution.play` of the session's graph. The honest prover
is `honestReply` as a function of the messages delivered to its turn (`honestArgs`): in the session each of its turns is
delivered every earlier message, so their number is the turn's position.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open FlockComplete (Tape)
open Lean (Json)
open Rounds (Message Handler)
open Rounds.Execution (Strategy)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **The honest prover as a function of the messages delivered to its turn**: `honestReply` at the position their
number names. -/
def honestArgs (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × Tape) (xs : List Message) : Option Message :=
  match honestReply H s t w ρ xs.length ⟨"prover", [], .none, fun _ _ => none, false⟩ xs with
  | .ok y => y
  | .error _ => none

theorem numbered_honest (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (i : ℕ)
    (r : Rounds.Round Ask) (xs : List Message) (party : r.party = "prover") (len : xs.length = i) :
    numbered (honestArgs H s t w ρ) i r xs = honestReply H s t w ρ i r xs := by
  subst len
  unfold numbered
  simp only [party, ↓reduceIte]
  rfl

/-- The numbered run against the honest prover read from its arguments is the run against `honestReply`. -/
theorem runAt_honest (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (first : Message)
    (ω : Live s) :
    runAt s first (numbered (honestArgs H s t w ρ)) ω = runAt s first (honestReply H s t w ρ) ω := by
  rw [runAt_eq]
  unfold runAtWith
  refine Rounds.interact_congr fun i r xs at_ len => ?_
  unfold live
  by_cases hv : r.party = "verifier"
  · simp only [hv, ↓reduceIte]
  · simp only [hv, ↓reduceIte]
    rcases argument_round at_ with v | ⟨party, deps⟩
    · exact absurd v hv
    · exact numbered_honest H w ρ i r xs party (len.trans deps)

/-- Core's run against the honest prover returns the verdict one exactly when the numbered run is accepted. -/
theorem playAt_honest (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (first : Message)
    (ω : Live s) :
    (playAt s first (Strategy.last (honestArgs H s t w ρ)) ω).1 () = some [true] ↔
      accepts s (honestReply H s t w ρ) first ω := by
  unfold accepts
  rw [← runAt_honest, runAt_eq, ← numbered_argued, ← accepted_graph]
  unfold graphRunAtWith playAt
  exact (Rounds.Execution.accepted_iff_play (liveG_argued s _ first ω) _ Fin.elim0).symm

/-- **Completeness of the plain argument on Core's execution.** `complete_of_fitted` with the run Core's `play`: on
every witness that satisfies the statement `t` the setup returned and at every tape, Core's run of the session's
graph against the table the honest prover induces returns the verdict one with probability at least
`1 - 2 (m - 13) / 2^128` over the live coins. -/
theorem complete_of_fitted_play {p : Plain.Profile} {sample : Json} {s : Setting} (h : fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hserved : Served s) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          ∀ w : Claims.Flock.Wit, Traced t w → ∀ ρ : ByteArray × Tape,
            1 - 2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 ≤
              Claims.Pr (fun ω : Live s =>
                (playAt s first (Strategy.last (honestArgs sha512 s t w ρ)) ω).1 () = some [true])) := by
  obtain ⟨t, hs, hC⟩ := complete_of_fitted h hT hc hserved
  refine ⟨t, hs, fun ha first hfirst w hw ρ => ?_⟩
  have run := hC ha first hfirst w hw ρ
  simp only [playAt_honest]
  exact run

end FlockArgument
