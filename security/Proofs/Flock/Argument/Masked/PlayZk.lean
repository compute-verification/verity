import Proofs.Flock.Argument.Masked.Shvzk
import Proofs.Flock.Argument.Masked.Play

/-!
# Masked Flock on Core's execution

Masked Flock is Flock at the masked profile (`Masked.ops`, the executable's `--zk`): the same session with a mask slot
in the table, so that what the verifier is sent can be simulated. A reader of masked Flock starts here; plain Flock's
entry is `Flock/Argument.lean`.

## What is fixed, and what the prover chooses

As for Flock. Fixed before any coin: the setting `s` (`Masked.setting p sample bound = .ok s`), from which masked
setup fixes the statement `t` and the graph `graphWith Masked.ops s`, and the prover, a `Rounds.Execution.Strategy σ`.
The verifier's first message `first` is a parameter and its live coins `ω : Live s` are uniform. The execution is
`playAtWith Masked.ops s first σ ω`, Core's `Rounds.Execution.play` of the graph against the reply table σ induces.

## What acceptance establishes

Each statement is about `play`. Each takes `PlainTags` and one table (`count ≤ 1`): no assumption. τ is the masked
table game's strategy the prover gives.

* **Soundness**, `sound_of_masked_setting_play` (`Masked/Play.lean`), for every σ, a probability over ω: on a
  statement with no witness the execution returns the verdict one with probability at most
  `Masked.knowledgeError execArith hs512 y.table K τ` = `epsSZ τ + K·adv₀SZ τ + 2^logLen₀/(e·K)`, at every `K ≥
  1`.
  Hypothesis: `Claims.Json.Good s.sample`, decidable: no assumption. The prover terms are probabilities that named
  finders output a SHA-512 collision (`Masked.knowledgeError_le_found`): an explicit break.
* **Knowledge soundness**, `knowledge_sound_of_masked_setting_play` (`Masked/Play.lean`), for every σ, a probability
  over ω and the coins of `K ≥ 1` reruns: the extractor reruns `play`, reads each execution's log, and fails with
  probability at most the same error. Hypothesis: `Good`. The masked plan agrees with the game at every such setting
  (`planAgreesZ`), so there is no plan hypothesis.
* **Completeness**, `complete_of_masked_fitted_play` (`Masked/Play.lean`), a probability over ω: at a setting
  `Masked.fitted` builds, on every witness that satisfies `t` and every tape, the execution against the honest
  strategy (`honestArgsZk`: the honest prover that sends nothing once a repetition's outer coins hold a `1`) returns
  the verdict one with probability at least `1 - δZk t`, `δZk t = (2 (m − 13) + 2 + 4 + 4m)/2^128`. Hypothesis:
  `ServedZk`, the checks `Masked.verify` makes and `Masked.setup` does not: no assumption.
* **Special honest-verifier zero knowledge**, `shvzk_of_masked_fitted_play` (this file), about the distribution of
  one execution's view over the honest prover's tape, at each fixed first message and coins. The view is the
  verifier's (`viewPlay`): the sequence of every turn's result in Core's log, an absent one included, which its
  verdict turn is delivered in full; its own coins are the public input. One simulator, given the coins and no
  witness (`simZk (readingZk s t y.table) w0`, read through `messagesOf`), is within statistical distance
  `2·nPreZk t·δ` of it on every witness that satisfies `t`. Hypothesis: `Claims.Hm96Hiding ZkView.My
  ZkView.saltHash δ`,
  that hm96 hides at `δ` at the pinned key: **a hypothesis still to be proved**, with no number here.
  `shvzk_of_masked_fitted_key_play`: within `2^-128` under the named assumption `hash-derived-key`
  (`Assumptions.Zk.HashDerivedKeyHm96`), an assumption on the primitive.

## How Verity uses it

No Lean application reads these statements yet. The masked instance of a selected statement (`Masked.Child.argued`,
`Composed.lean`) is ready for the two-stage bound, but the two-stage statement at the registered protocol's execution
is proved for the plain profile only (`two_stage_run_play`). The first missing piece is that run at `Masked.ops`.

## Not established

* Zero knowledge against a verifier that departs from the protocol, or whose coins are not given in advance.
* That the deployed prover's frames are the honest strategy's, and, in Lean, that a fitted setting with a satisfying
  witness exists. Runtime evidence only.
* A bound on the pinned key's own gap: without `hash-derived-key` the zero-knowledge statement has no number.
* Error terms in σ: they read the prover as the numbered reply `numbered (remembered s.schedule.turns σ)`.

## The proofs' internal form

Each statement is derived from one on the numbered loop: `sound_of_masked_setting`,
`knowledge_sound_of_masked_setting` (`Masked/Headline.lean`), `complete_of_masked_fitted` (`Masked/Accepts.lean`),
`shvzk_of_masked_fitted` and `_key` (`Masked/Shvzk.lean`), by `Rounds.Execution.interact_play`, `graphOf_strategy`
and, for the view, `viewPlay_honest`.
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
