import Proofs.Constructions.Flock.Masked.Table
import Proofs.Constructions.Flock.Masked.Knowledge
import Proofs.Flock.Recursive.Witness
import evidence.Reference.Flock.Session

/-!
# The statements of the masked chain

What masked Flock is proved to satisfy at Core's run, each as a `Prop`: the deployed masked table of masked setup, the
plan's agreement with the game, and the decision's accept. They differ from Flock's in `Ops` alone.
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
    FlockTags p.files.tags → p.files.count ≤ 1 → Verity.Flock.Masked.setup p sample = .ok (spec, t) →
    spec = t.spec ∧ _root_.Flock.Zk.shapeOk t = .ok () ∧
      ∃ y : SampleSetupZKH (Recursion.Witness.toExec p.files) spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm sample),
        y.x.st = t ∧ MaskSlot t ∧ y.table.M1 ∧ ∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)

/-- Every repetition of the masked table, at every pair of link points, draws a prefix of the setting's plan, or leaves
it after a refused opening. -/
def PlanAgreesZ (s : Setting) (Tz : TabZK 𝔽 s.spec.mPts) : Prop :=
  ∀ (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2),
    Nonempty (Shape (Coding.Std (recordWire s.spec.mPts).coins) s.schedule.plan (repZCAt execArith hs512 Tz pts r))

end FlockArgument.Masked.Plan
