import Proofs.Constructions.Flock.Masked.Shvzk
import Proofs.Constructions.Flock.Masked.Play

/-!
# Special honest-verifier zero knowledge of masked Flock on Core's execution

About the distribution of one execution's view over the honest prover's tape, at each fixed first message and coins. The
map of every headline, with what it assumes and what it leaves open, is `Constructions/Flock.lean`.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- What the verifier observes of one run: every turn's result in order, an absent one included. -/
def viewPlay (s : Setting) (σ : Rounds.Execution.Strategy) (first : Message) (ω : Live s) : List (Option Message) :=
  Rounds.Execution.results (playAtWith Verity.Flock.Masked.ops s first σ ω).2

/-- A numbered run's history as the list of its messages; a run that threw shows none. -/
def messagesOf : Except String History → List (Option Message)
  | .ok h => h.toList
  | .error _ => []

/-- The log of the run against the honest prover shows the messages of the numbered run against `honestReplyZkR`. -/
theorem viewPlay_honest (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (first : Message) (ω : Live s) :
    viewPlay s (Rounds.Execution.Strategy.last (honestArgsZk H s t w ρ)) first ω =
      messagesOf (viewZk s (honestReplyZkR H s t w ρ) first ω) := by
  unfold viewZk viewPlay
  rw [← runAt_honestZk]
  have written := recorded_playAtWith Verity.Flock.Masked.ops s first (honestArgsZk H s t w ρ) ω
  rw [graphRunAtWith_eq, numbered_argued] at written
  cases run : runAtWith Verity.Flock.Masked.ops s first (numbered (honestArgsZk H s t w ρ)) ω with
  | error e => simp [run, recorded, Except.map] at written
  | ok h =>
    simp only [run, recorded, Except.map, Except.ok.injEq, Prod.mk.injEq] at written
    simp [messagesOf, ← written.2]

/-- Special honest-verifier zero knowledge of the numbered run is Core's execution's, the simulator read through
`messagesOf`. -/
theorem ShvzkWithin.play {W : TapeWindow} {H : Hash.Msg → Hash.Msg}
    {sim : Unit × (Message × Live s) → PMF (Except String History)} {ε : ℝ≥0∞}
    (h : ShvzkWithin t W (honestReplyZkR H s t) (viewZk s) sim ε) :
    ShvzkWithin t W (fun w ρ => Rounds.Execution.Strategy.last (honestArgsZk H s t w ρ)) (viewPlay s)
      (fun u => messagesOf <$> sim u) ε :=
  Security.SHVZK.execution messagesOf (fun _ w x c => viewPlay_honest H w (W.tape x) c.1 c.2)
    (fun _ _ close => close.map messagesOf) (fun _ eq => by subst eq; rfl) h

/-- Special honest-verifier zero knowledge of masked Flock on Core's execution: at each fixed first message and coins,
the view's distribution over the honest prover's tape is within `2·nPreZk t·δ` of one simulator's. -/
theorem shvzk_of_masked_fitted_play {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : Witness (tabZk y.table t).S.m,
        ShvzkWithin t windowZk (fun w ρ => Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) (viewPlay s)
          (fun u => messagesOf <$> simZk (readingZk s t y.table) w0 u) (2 * (nPreZk t : ℝ≥0∞) * δ) := by
  obtain ⟨t, hs, y, hy, hK⟩ := shvzk_of_masked_fitted h hT hc
  exact ⟨t, hs, y, hy, fun hδ w0 => (hK hδ w0).play⟩

/-- The same within `2^-128`, under the named assumption `hash-derived-key`. -/
theorem shvzk_of_masked_fitted_key_play (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96)
    {p : Plain.Profile} {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ w0 : Witness (tabZk y.table t).S.m,
        ShvzkWithin t windowZk (fun w ρ => Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) (viewPlay s)
          (fun u => messagesOf <$> simZk (readingZk s t y.table) w0 u) ((2 : ℝ≥0∞) ^ (-128 : ℤ)) := by
  obtain ⟨t, hs, y, hy, hK⟩ := shvzk_of_masked_fitted_play h hT hc
  exact ⟨t, hs, y, hy, fun w0 => (hK hKey w0).mono (two_nPreZk_mul_le (nPreZk_le_of_fitted h hT hc hs) le_rfl)⟩

end FlockArgument.Masked
