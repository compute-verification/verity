import Proofs.Flock.Argument.Masked.Plan
import Proofs.Flock.Argument.Run.Ops
import Proofs.Flock.Recursive.Witness
import evidence.Constructions.Flock.Zk

/-!
# What the masked executable's setup and setting accept

`Masked.setup` is `Plain.setupWith true Masked.tags`: `Refusals.setup` at `zk = true` under the `--zk` identity's tags.
Where it accepts a profile of the plain tag class with one table, its statement is `Stmt.setupHidden`'s at the `--zk`
inputs of the profile's files (`Recursion.Witness.toExec`, read by `zkTags`, `zkCoins`) and passes `Zk.shapeOk`
(`masked_setupHidden`), so `maskedTable_of_setupHidden` gives its deployed masked table (`maskedTable_of_setup`, item 1
of `Masked/Plan.lean`). `masked_verify`: the masked verifier accepts only where `Zk.verify` accepts at masked setup's
statement, and with `decisionWith_verify` the masked decision is `verify --zk` (`decisionIsZkVerify`, item 2).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkExec FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.ZkLink
open FlockSoundness.Discharge.Composed
open _root_.Flock (SessionSpec Stmt V Setup Tags)
open Rounds (Message)

variable {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt}

/-- **The coins masked setup reads are `verify --zk`'s** for one table. -/
theorem zkCoins_toExec (hc : p.files.count ≤ 1) :
    zkCoins (Recursion.Witness.toExec p.files) = .tree (_root_.Flock.Zk.coinSpec #[p.files.tags.table]) := by
  unfold zkCoins _root_.Flock.Tags.tableNames
  exact congrArg (fun a => _root_.Flock.Coins.tree (_root_.Flock.Zk.coinSpec a)) (ite_eq_left hc)

/-- **Masked setup's statement is `Stmt.setupHidden`'s at the `--zk` inputs, and passes `Zk.shapeOk`**, for a
profile of the plain tag class with one table; its session is its statement's. -/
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
  have key : ∀ b : Bool, (if b = true then (pure (st.spec, st) : V (SessionSpec × Stmt))
      else (throw "different proof dimensions" : V PUnit) >>= fun _ => pure (st.spec, st)) = .ok (spec, t) →
      (st.spec, st) = (spec, t) := fun b hb => by
    cases b
    · cases hb
    · exact Except.ok.inj hb
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (key _ h)
  refine ⟨?_, rfl, by simpa using hz⟩
  rw [zkCoins_toExec hc]
  exact hst

/-- **Item 1: masked setup gives the deployed masked table** (`Plan.MaskedTableOfSetup`). -/
theorem maskedTable_of_setup : Plan.MaskedTableOfSetup := by
  intro n p sample spec t hT hc h
  obtain ⟨hst, rfl, hz⟩ := masked_setupHidden hT hc h
  obtain ⟨y, hy, hM, hM1, hS⟩ := maskedTable_of_setupHidden (I := Recursion.Witness.toExec p.files) (n := n)
    (mPts := t.spec.mPts) hT.untyped hst hz rfl
  exact ⟨rfl, hz, y, hy, hM, hM1, _, hS⟩

open FlockSoundness.Discharge.ZkSession in
/-- The masked table of masked setup with the bound `2^-203` and its schedule: `Zk.schedule`'s at `t`, with its
`t_pad`. `maskedTable_of_setup` read at the deployed table. -/
theorem maskedTable_of_setup_sch {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec}
    {t : Stmt} (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Masked.setup p sample = .ok (spec, t)) :
    ∃ (hwf : StmtWF t) (Tz : TabZK FlockLevel3.GF128 spec.mPts), Tz.S = stmtOf t hwf (regionsOf t) ∧ MaskSlot t ∧ Tz.M1 ∧
      Tz.bound ≤ ENNReal.ofReal ((2 : ℝ) ^ (-(203 : ℝ))) ∧
      ∃ sch tPad, _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad) ∧ Tz.sch = schedOf sch ∧ Tz.t = tPad := by
  obtain ⟨-, -, y, hy, hM, hM1, hwf, hS⟩ := maskedTable_of_setup (n := 0) hT hc h
  have hz := y.hz
  rw [hy] at hz
  exact ⟨hwf, y.table, hS, hM, hM1, y.table.bound_le_m1 FlockLevel3.card_F hM1, y.sch, y.tPad, hz, rfl, rfl⟩

/-- **The masked verifier accepts only where `Zk.verify` does**, at masked setup's statement. -/
theorem masked_verify {text : String} {proofs : Array ByteArray}
    (h : Verity.Flock.Masked.verify p sample text proofs = .ok ()) :
    ∃ spec t, Verity.Flock.Masked.setup p sample = .ok (spec, t) ∧
      _root_.Flock.Zk.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  unfold Verity.Flock.Masked.verify at h
  exact verifyWith_ok h

/-- **Item 2: the masked decision is `verify --zk`** (`Plan.DecisionIsZkVerify`). -/
theorem decisionIsZkVerify : Plan.DecisionIsZkVerify := by
  intro p sample bound s hs ms hd
  obtain ⟨t, -, hsu, -⟩ := settingWith_ok Verity.Flock.Masked.ops hs
  obtain ⟨m, text, hb, hw, hv⟩ := decisionWith_verify Verity.Flock.Masked.ops hd
  obtain ⟨spec', t', hsu', hz⟩ := masked_verify hv
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj (hsu.symm.trans hsu'))
  exact ⟨t, m, text, hsu, hb, hw, hz⟩

end FlockArgument.Masked
