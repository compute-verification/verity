import Proofs.Flock.Argument.Masked.Shvzk
import Proofs.Flock.Argument.Masked.Play

/-!
# Masked Flock on Core's execution

Masked Flock is Flock at the masked profile (`Masked.ops`, the executable's `--zk`): the same session with a mask slot
in the table, so that what the verifier is sent can be simulated. This is its entry; Flock's is `Flock/Argument.lean`.

## What is fixed, and what the prover chooses

As for Flock. Fixed before any coin: the setting `s` (`Masked.setting p sample bound = .ok s`), from which masked setup
fixes the statement `t` and the graph `graphWith Masked.ops s`, and the prover, any `Rounds.Execution.Strategy σ`. The
verifier's first message `first` is a parameter and its live coins `ω : Live s` are uniform. One execution is
`playAtWith Masked.ops s first σ ω`, Core's `play` of the graph, accepted when it returns the verdict one.

## What acceptance establishes

Each statement takes `PlainTags` and one table (`count ≤ 1`): no assumption. `τ` is the masked table game's strategy
that `σ` gives.

* **Soundness**, `sound_of_masked_setting_play` (`Masked/Play.lean`), for any prover, a probability over `ω`: on a
  statement with no witness the execution is accepted with probability at most
  `Masked.knowledgeError execArith hs512 y.table K τ` = `epsSZ τ + K·adv₀SZ τ + 2^logLen₀/(e·K)`, at every `K ≥ 1`.
  Hypothesis: `Claims.Json.Good s.sample`, decidable: no assumption. The prover terms are at most the probabilities that
  named finders output a SHA-512 collision (`Masked.knowledgeError_le_found`): an explicit break.
* **Knowledge soundness**, `knowledge_sound_of_masked_setting_play` (`Masked/Play.lean`), for any prover, a probability
  over `ω` and the coins of `K ≥ 1` reruns: the extractor reruns `play`, reads each execution's log, and an execution is
  accepted while it returns no witness with probability at most the same error. Hypothesis: `Good`. The masked plan
  agrees with the game at every such setting (`planAgreesZ`), so there is no hypothesis on the plan.
* **Completeness**, `complete_of_masked_fitted_play` (`Masked/Play.lean`), a probability over `ω`: at a setting
  `Masked.fitted` builds, on every witness that satisfies `t` and every tape, the execution against the honest prover
  (`honestArgsZk`, which sends nothing once a repetition's outer coins hold a `1`) is accepted with probability at least
  `1 - δZk t`, `δZk t = (2 (m − 13) + 2 + 4 + 4m)/2^128`. Hypotheses: `ServedZk`, the checks `Masked.verify` makes and
  `Masked.setup` does not, and the first message's length: no assumption.
* **Special honest-verifier zero knowledge**, `shvzk_of_masked_fitted_play` (this file), about the distribution of one
  execution's view over the honest prover's tape, at each fixed first message and coins. The view (`viewPlay`) is the
  sequence of every turn's result in Core's log, an absent one included; the verifier's own coins are the public input.
  One simulator, given the coins and no witness (`simZk (readingZk s t y.table) w0`, read through `messagesOf`), is
  within statistical distance `2·nPreZk t·δ` of it on every witness that satisfies `t`. Hypothesis:
  `Claims.Hm96Hiding ZkView.My ZkView.saltHash δ`, that hm96 hides at `δ` at the pinned key: a `Prop` still to be
  proved, with no number here. `shvzk_of_masked_fitted_key_play`: within `2^-128` under `hash-derived-key`
  (`Assumptions.Zk.HashDerivedKeyHm96`), a named assumption on the primitive.

## How Verity uses it

No Lean application reads these statements yet. `Masked.Child.argued` (`Spot/Children.lean`) is a selected child under
masked Flock in the form SPOT reads, but the value at a registered table, `spot_flock_registered`, is for Flock only.

## Not established

* Zero knowledge against a verifier that departs from the protocol, or whose coins are not given in advance.
* That the deployed prover's frames are the honest prover's here, and, in Lean, that a fitted setting with a satisfying
  witness exists.
* A bound on the pinned key's own gap: without `hash-derived-key` the zero-knowledge statement has no number.
* A bound on the soundness errors that does not read the prover: their terms are at the numbered reply
  `numbered (remembered s.schedule.turns σ)`.

Each statement is derived from one on the numbered loop (`Masked/Headline.lean`, `Masked/Accepts.lean`,
`Masked/Shvzk.lean`), which no statement above reads.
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

/-- Special honest-verifier zero knowledge of masked Flock on Core's execution: at each fixed first message and coins,
the view's distribution over the honest prover's tape is within `2·nPreZk t·δ` of one simulator's. -/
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

/-- The same within `2^-128`, under the named assumption `hash-derived-key`. -/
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
