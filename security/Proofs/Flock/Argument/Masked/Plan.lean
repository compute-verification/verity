import Proofs.Flock.Argument.Masked.Table
import Proofs.Flock.Argument.Masked.Knowledge
import Proofs.Flock.Recursive.Witness
import evidence.Reference.Flock.Session

/-!
# The statements of the masked chain

What masked Flock is proved to satisfy at Core's run, each as a `Prop`: the deployed masked table of masked setup, the
decision as `Zk.verify`, the plan's agreement with the game, and the two headlines. They differ from Flock's in `Ops`
alone.
-/

namespace FlockArgument.Masked.Plan

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec
open FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.Composed Verity.Game
open _root_.Flock (SessionSpec Stmt V Setup)
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

/-- The `--zk` inputs of a setting's profile, as the deployed chain reads them. -/
abbrev zkIn (s : Setting) : Exec.Inputs := Recursion.Witness.toExec s.profile.files

/-- The statement masked setup returns passes `Zk.shapeOk`, and its deployed masked table is over the statement Flock's
chain reads, with a mask slot and at Flock ZK's parameters. -/
def MaskedTableOfSetup : Prop :=
  ∀ {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt},
    PlainTags p.files.tags → p.files.count ≤ 1 → Verity.Flock.Masked.setup p sample = .ok (spec, t) →
    spec = t.spec ∧ _root_.Flock.Zk.shapeOk t = .ok () ∧
      ∃ y : SampleSetupZKH (Recursion.Witness.toExec p.files) spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm sample),
        y.x.st = t ∧ MaskSlot t ∧ y.table.M1 ∧ ∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)

/-- The messages the masked decision accepts are whole bytes, and `Zk.verify` accepts the record written from them with
the proof files their two frames decode to, at masked setup's statement. -/
def DecisionIsZkVerify : Prop :=
  ∀ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    Verity.Flock.Masked.setting p sample bound = .ok s →
    ∀ ms : List Message, (Verity.Flock.Masked.decision s ms).isOk = true →
      ∃ t m text, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧ bytes ms = some m ∧
        record s m.toArray (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty)
          (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) = .ok text ∧
        _root_.Flock.Zk.verify s.spec #[Setup.ofCircuit t] text (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty)
          (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) = .ok ()

/-- Every repetition of the masked table, at every pair of link points, draws a prefix of the setting's plan, or leaves
it after a refused opening. -/
def PlanAgreesZ (s : Setting) (Tz : TabZK 𝔽 s.spec.mPts) : Prop :=
  ∀ (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2),
    Nonempty (Shape (Coding.Std (recordWire s.spec.mPts).coins) s.schedule.plan (repZCAt execArith hs512 Tz pts r))

/-- Soundness of masked Flock at Core's run: on a statement no witness satisfies, any prover is accepted with
probability at most the masked knowledge error at `K` reruns, for every `K ≥ 1`, over the live coins. -/
def SoundOfMaskedSetting : Prop :=
  ∀ {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    Verity.Flock.Masked.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    Claims.Json.Good s.sample →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : SampleSetupZKH (zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample), y.x.st = t ∧
        MaskSlot t ∧ y.table.M1 ∧
        ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 y.table),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ (prover : Rounds.Reply Ask) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ K : ℕ, 1 ≤ K →
                Claims.Pr (fun ω : Live s => Accepted s (runAtWith Verity.Flock.Masked.ops s first prover ω)) ≤
                  knowledgeError execArith hs512 y.table K (strategy prover first)

open Classical in
/-- Knowledge soundness of masked Flock at Core's run, one extractor for every first message: a probability over the
live coins and the reruns', at most the masked knowledge error. -/
def KnowledgeSoundOfMaskedSetting : Prop :=
  ∀ {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    Verity.Flock.Masked.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    Claims.Json.Good s.sample →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : SampleSetupZKH (zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample), y.x.st = t ∧
        MaskSlot t ∧ y.table.M1 ∧
        ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
          ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 y.table),
          ∀ reruns : ℕ, 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => runAtWith Verity.Flock.Masked.ops s first (Pv first) (c first))
              (fun _ run => Accepted s run)
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
              (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
                Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
                    ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                      @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                  knowledgeError execArith hs512 y.table reruns (strategy (Pv first) first))

end FlockArgument.Masked.Plan
