import Proofs.Constructions.Flock.Masked.Table
import Proofs.Constructions.Flock.Masked.Knowledge
import Proofs.Constructions.Flock.Run.Ops
import Proofs.Flock.Recursive.Witness
import evidence.Reference.Flock.Session

/-!
# What the masked executable's setup and verifier accept

`maskedTable_of_setup`: masked setup gives the deployed masked table. `masked_verify`: the masked verifier accepts
only where `Zk.verify` does.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkExec FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.ZkLink
open FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkSession
open _root_.Flock (SessionSpec Stmt V Setup Tags)
open Rounds (Message)

variable {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt}

/-- The masked tags are of the circuit profile's class, and name the profile's table. -/
theorem masked_tags (hT : PlainTags p.files.tags) : PlainTags (Verity.Flock.Masked.tags p.files) :=
  ⟨hT.hidden, hT.hm96, hT.leaf, hT.untyped, hT.flat, hT.retain⟩

/-- The coins masked setup reads are `verify --zk`'s, for one table. -/
theorem zkCoins_toExec (hc : p.files.count ≤ 1) :
    zkCoins (Recursion.Witness.toExec p.files) = .tree (_root_.Flock.Zk.coinSpec #[p.files.tags.table]) := by
  unfold zkCoins _root_.Flock.Tags.tableNames
  exact congrArg (fun a => _root_.Flock.Coins.tree (_root_.Flock.Zk.coinSpec a)) (ite_eq_left hc)

/-- Masked setup's statement is `Stmt.setupHidden`'s at the `--zk` inputs and passes `Zk.shapeOk`, for a profile of the
circuit profile's tag class with one table; its session is its statement's. -/
theorem masked_setupHidden (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t)) :
    Stmt.setupHidden (zkTags (Recursion.Witness.toExec p.files)) p.files.circuitFile p.files.publicFile
        (zkCoins (Recursion.Witness.toExec p.files)) p.files.tables (some (_root_.Flock.norm sample)) p.files.partition
        p.files.program = .ok t ∧ spec = t.spec ∧ _root_.Flock.Zk.shapeOk t = .ok () := by
  unfold Verity.Flock.Masked.setup Verity.Flock.Plain.setupWith at h
  obtain ⟨⟨spec', sts⟩, hs, h⟩ := ebind_ok h
  have hh : (Verity.Flock.Masked.tags p.files).hiddenOutputs = true := hT.hidden
  have hm : (Verity.Flock.Masked.tags p.files).hm96Rows = true := hT.hm96
  have hz := shapeOk_of_setup hs
  obtain ⟨st, hst, rfl, rfl⟩ := setupHidden_of_setup hh hm hc hs
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (dimensions_ok (a := (st.spec, st)) h)
  refine ⟨?_, rfl, by simpa using hz⟩
  rw [zkCoins_toExec hc]
  exact hst

/-- The statement masked setup returns passes `Zk.shapeOk`, and its deployed masked table is over the statement Flock's
chain reads, with a mask slot and at Flock ZK's parameters. -/
theorem maskedTable_of_setup {n : ℕ} (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t)) :
    spec = t.spec ∧ _root_.Flock.Zk.shapeOk t = .ok () ∧
      ∃ y : SampleSetupZKH (Recursion.Witness.toExec p.files) spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm sample),
        y.x.st = t ∧ MaskSlot t ∧ y.table.M1 ∧ ∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t) := by
  obtain ⟨hst, rfl, hz⟩ := masked_setupHidden hT hc h
  obtain ⟨y, hy, hM, hM1, hS⟩ := maskedTable_of_setupHidden (I := Recursion.Witness.toExec p.files) (n := n)
    (mPts := t.spec.mPts) hT.untyped hst hz rfl
  exact ⟨rfl, hz, y, hy, hM, hM1, _, hS⟩

/-- The masked verifier accepts only where `Zk.verify` does, at masked setup's statement. -/
theorem masked_verify {text : String} {proofs : Array ByteArray}
    (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    (h : Verity.Flock.Masked.verify p sample text proofs = .ok ()) :
    _root_.Flock.Zk.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  unfold Verity.Flock.Masked.verify at h
  exact verifyWith_ok h hs

/-- The `--zk` inputs of a setting's profile, as the deployed chain reads them. -/
abbrev Plan.zkIn (s : Setting) : Exec.Inputs := Recursion.Witness.toExec s.profile.files

/-- Every repetition of the masked table, at every pair of link points, draws a prefix of the setting's plan, or leaves
it after a refused opening. -/
def Plan.PlanAgreesZ (s : Setting) (Tz : TabZK FlockLevel3.GF128 s.spec.mPts) : Prop :=
  ∀ (pts : Fin 2 → Fin s.spec.mPts → FlockLevel3.GF128) (r : Fin 2),
    Nonempty (Shape (Coding.Std (recordWire s.spec.mPts).coins) s.schedule.plan (repZCAt execArith hs512 Tz pts r))

end FlockArgument.Masked
