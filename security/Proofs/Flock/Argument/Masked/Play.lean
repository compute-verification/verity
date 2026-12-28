import Proofs.Flock.Argument.Masked.Headline
import Proofs.Flock.Argument.Masked.Accepts
import Proofs.Flock.Argument.Play

/-!
# Masked Flock on Core's execution

The masked headlines with the run taken from Core's `Rounds.Execution.play` of the masked session's graph
(`graphWith Masked.ops s`). The prover is a `Rounds.Execution.Strategy`, a function of everything delivered to its
turns so far; the bounds read it as the numbered reply `numbered (remembered s.schedule.turns σ)`. The honest prover
is `honestReplyZkR` read from the messages delivered to its turn (`honestArgsZk`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

section Sound

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec
open FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.Composed Verity.Game
open _root_.Flock (SessionSpec Stmt V Setup)
open Rounds (Message History)

variable {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}

/-- Core's run of the masked graph against a strategy returns the verdict one exactly when the numbered masked run
against its numbered reply is accepted. -/
theorem playAt_accepted (first : Message) (σ : Rounds.Execution.Strategy) (ω : Live s) :
    (playAtWith Verity.Flock.Masked.ops s first σ ω).1 () = some [true] ↔
      Accepted s (runAtWith Verity.Flock.Masked.ops s first (numbered (remembered s.schedule.turns σ)) ω) := by
  rw [playAtWith_remembered]
  exact playAtWith_accepted _ s first _ ω

/-- **Soundness of the masked argument on Core's execution.** `sound_of_masked_setting` for any prover `σ`, a
function of everything delivered to its turns so far, with the run Core's `play` of the masked session's graph. -/
theorem sound_of_masked_setting_play (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample), y.x.st = t ∧
        MaskSlot t ∧ y.table.M1 ∧
        ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 y.table),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ (σ : Rounds.Execution.Strategy) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ K : ℕ, 1 ≤ K →
                Claims.Pr (fun ω : Live s =>
                    (playAtWith Verity.Flock.Masked.ops s first σ ω).1 () = some [true]) ≤
                  knowledgeError execArith hs512 y.table K
                    (strategy (numbered (remembered s.schedule.turns σ)) first) := by
  obtain ⟨t, hs, y, hy, hM, hM1, strategy, sound⟩ := sound_of_masked_setting (n := n) h hT hc hgood
  refine ⟨t, hs, y, hy, hM, hM1, strategy, fun tb l htab hl σ first hno K hK => ?_⟩
  simp only [playAt_accepted]
  exact sound tb l htab hl _ first hno K hK

open Classical in
/-- **Knowledge soundness of the masked argument on Core's execution.** `knowledge_sound_of_masked_setting` with the
prover a function of everything delivered to its turns so far and the run Core's `play`: the extractor reruns `play`
and reads each run's log. -/
theorem knowledge_sound_of_masked_setting_play (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample), y.x.st = t ∧
        MaskSlot t ∧ y.table.M1 ∧
        ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
          ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 y.table),
          ∀ reruns : ℕ, 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Execution.Strategy)
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => playAtWith Verity.Flock.Masked.ops s first (Pv first) (c first))
              (fun _ run => run.1 () = some [true])
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
              (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
                Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
                    ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                      @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                  knowledgeError execArith hs512 y.table reruns
                    (strategy (numbered (remembered s.schedule.turns (Pv first))) first)) := by
  obtain ⟨t, hs, y, hy, hM, hM1, know⟩ := knowledge_sound_of_masked_setting (n := n) h hT hc hgood
  refine ⟨t, hs, y, hy, hM, hM1, fun tb l htab hl => ?_⟩
  obtain ⟨strategy, ks⟩ := know tb l htab hl
  refine ⟨strategy, fun reruns hK => ?_⟩
  have numberedRun : ∀ (σ : Rounds.Execution.Strategy) (first : Message) (ω : Live s),
      (recorded (playAtWith Verity.Flock.Masked.ops s first σ ω)).map (·.2) =
        runAtWith Verity.Flock.Masked.ops s first (numbered (remembered s.schedule.turns σ)) ω := fun σ first ω => by
    rw [playAtWith_remembered, recorded_playAtWith, runAtWith_of_graph, numbered_argued]
  exact Security.KnowledgeSound.execution
    (φ := ((fun Pv first => numbered (remembered s.schedule.turns (Pv first))) :
      (Message → Rounds.Execution.Strategy) → Message → Rounds.Reply Ask))
    (f := fun r => (recorded r).map (·.2))
    (run := fun (Pv : Message → Rounds.Reply Ask) (c : Message → Live s) (first : Message) =>
      runAtWith Verity.Flock.Masked.ops s first (Pv first) (c first))
    (run' := fun (Pv : Message → Rounds.Execution.Strategy) (c : Message → Live s) (first : Message) =>
      playAtWith Verity.Flock.Masked.ops s first (Pv first) (c first))
    (accepts' := fun _ run => run.1 () = some [true])
    (efficient' := fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
    (hrun := fun (Pv : Message → Rounds.Execution.Strategy) (c : Message → Live s) (first : Message) =>
      numberedRun (Pv first) first (c first))
    (hacc := fun (Pv : Message → Rounds.Execution.Strategy) (c : Message → Live s) (first : Message) =>
      playAt_accepted first (Pv first) (c first))
    (heff := fun Ex hEx x seed oracle => by rw [Security.Extractor.reruns_comap]; exact hEx x seed _)
    (ks reruns hK)

end Sound

section Complete

open Verity Verity.Flock Verity.Flock.Argument FlockArgument
open FlockDeploy (sha512)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **The honest masked prover as a function of the messages delivered to its turn**: `honestReplyZkR` at the
position their number names. -/
noncomputable def honestArgsZk (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt)
    (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk) (xs : List Message) : Option Message :=
  match honestReplyZkR H s t w ρ xs.length ⟨"prover", [], .none, fun _ _ => none, false⟩ xs with
  | .ok y => y
  | .error _ => none

theorem numbered_honestZk (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (i : ℕ) (r : Rounds.Round Ask) (xs : List Message) (party : r.party = "prover") (len : xs.length = i) :
    numbered (honestArgsZk H s t w ρ) i r xs = honestReplyZkR H s t w ρ i r xs := by
  subst len
  unfold numbered honestArgsZk honestReplyZkR
  simp only [party, ↓reduceIte]
  by_cases stops : StopsAt s t (answers xs) xs.length
  · simp only [stops, ↓reduceIte]
  · simp only [stops, ↓reduceIte]
    rfl

/-- The numbered masked run against the honest prover read from its arguments is the run against
`honestReplyZkR`. -/
theorem runAt_honestZk (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (first : Message) (ω : Live s) :
    runAtWith Verity.Flock.Masked.ops s first (numbered (honestArgsZk H s t w ρ)) ω =
      runAtWith Verity.Flock.Masked.ops s first (honestReplyZkR H s t w ρ) ω := by
  unfold runAtWith
  refine Rounds.interact_congr fun i r xs at_ len => ?_
  unfold live
  by_cases hv : r.party = "verifier"
  · simp only [hv, ↓reduceIte]
  · simp only [hv, ↓reduceIte]
    rcases argument_round at_ with v | ⟨party, deps⟩
    · exact absurd v hv
    · exact numbered_honestZk H w ρ i r xs party (len.trans deps)

/-- **Completeness of the masked argument on Core's execution.** `complete_of_masked_fitted` with the run Core's
`play`: on every witness that satisfies the statement and at every tape, Core's run of the masked session's graph
against the table the honest prover induces returns the verdict one with probability at least `1 - δZk t` over the
live coins. -/
theorem complete_of_masked_fitted_play {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hV : ServedZk s) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ first : Message, first.length = 8 * 320 - 1 →
        ∀ w : Claims.Flock.Wit, Traced t w → ∀ ρ : ByteArray × FlockComplete.TapeZk,
          1 - δZk t ≤ Claims.Pr (fun ω : Live s =>
            (playAtWith Verity.Flock.Masked.ops s first
              (Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) ω).1 () = some [true]) := by
  obtain ⟨t, hs, hC⟩ := complete_of_masked_fitted h hT hc hV
  refine ⟨t, hs, fun first hfirst w hw ρ => ?_⟩
  have run := hC first hfirst w hw ρ
  have event : ∀ ω : Live s, (playAtWith Verity.Flock.Masked.ops s first
      (Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) ω).1 () = some [true] ↔
      acceptsWith Verity.Flock.Masked.ops s (honestReplyZkR sha512 s t w ρ) first ω := fun ω => by
    rw [playAtWith_accepted]
    unfold acceptsWith
    rw [runAt_honestZk]
  simp only [event]
  exact run

end Complete

end FlockArgument.Masked
