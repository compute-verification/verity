import Proofs.Flock.Argument.Masked.Shvzk
import Proofs.Flock.Argument.Masked.Play

/-!
# Zero knowledge of masked Flock on Core's execution

`shvzk_of_masked_fitted` with the view taken from Core's log. The view is every turn's result in the log of Core's
`play` of the masked session's graph, in order (`viewPlay`): what the verifier is delivered at its verdict turn, which
reads every earlier message, beside its own coins, which are the public input. The simulator is the numbered one's,
its history read as that list (`messagesOf`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **What Core's log shows of one run**: every turn's result in order, an absent one included. The verdict turn is
delivered every earlier one, so this is what the verifier observes. -/
def viewPlay (s : Setting) (σ : Rounds.Execution.Strategy) (first : Message) (ω : Live s) : List (Option Message) :=
  Rounds.Execution.results (playAtWith Verity.Flock.Masked.ops s first σ ω).2

/-- A numbered run's history as the list of its messages; a run that threw shows none. -/
def messagesOf : Except String History → List (Option Message)
  | .ok h => h.toList
  | .error _ => []

/-- Core's log of the run against the honest prover shows the messages of the numbered run against
`honestReplyZkR`. -/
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

/-- **SHVZK of the masked argument on Core's execution**, within `2·nPreZk t·δ` where hm96 hides at `δ`:
`shvzk_of_masked_fitted` with the view Core's log of `play` (`viewPlay`), the honest prover `honestReplyZkR` read from
the messages delivered to its turn, and the simulator `simZk (readingZk s t y.table) w0` with its history read as the
list of its messages. -/
theorem shvzk_of_masked_fitted_play {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : Witness (tabZk y.table t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w (windowZk.tape x)))
          (fun c : Message × Live s => c)
          (fun σ c _ => viewPlay s σ c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = fun u => messagesOf <$> simZk (readingZk s t y.table) w0 u)
          (StatClose (2 * (nPreZk t : ℝ≥0∞) * δ)) := by
  obtain ⟨t, hs, y, hy, hK⟩ := shvzk_of_masked_fitted h hT hc
  refine ⟨t, hs, y, hy, fun hδ w0 => ?_⟩
  exact Security.SHVZK.execution messagesOf
    (fun _ w x c => viewPlay_honest sha512 w (windowZk.tape x) c.1 c.2)
    (fun a b close => close.map messagesOf)
    (fun sim eq => by subst eq; rfl)
    (hK hδ w0)

/-- **Within `2^-128` under `hash-derived-key`**, on Core's execution: `shvzk_of_masked_fitted_key` with the view
Core's log of `play`. -/
theorem shvzk_of_masked_fitted_key_play (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96)
    {p : Plain.Profile} {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ w0 : Witness (tabZk y.table t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w (windowZk.tape x)))
          (fun c : Message × Live s => c)
          (fun σ c _ => viewPlay s σ c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = fun u => messagesOf <$> simZk (readingZk s t y.table) w0 u)
          (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, y, hy, hK⟩ := shvzk_of_masked_fitted_key hKey h hT hc
  refine ⟨t, hs, y, hy, fun w0 => ?_⟩
  exact Security.SHVZK.execution messagesOf
    (fun _ w x c => viewPlay_honest sha512 w (windowZk.tape x) c.1 c.2)
    (fun a b close => close.map messagesOf)
    (fun sim eq => by subst eq; rfl)
    (hK w0)

end FlockArgument.Masked
