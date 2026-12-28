import Proofs.Flock.Veil
import Proofs.Flock.Soundness.Discharge.ZkHidden.Theorems
import Proofs.Flock.Soundness.Discharge.ZkLink.M1
import Proofs.Flock.Soundness.Discharge.FailClosed.Mask
import Proofs.Flock.Claims.ZK.MaskedTables
import Proofs.Flock.Argument.Statement.Premises
import evidence.Reference.Flock.Session

/-!
# The masked table of what masked setup returns

Masked setup is `Stmt.setupHidden` at the `--zk` inputs (`zkInputs`: the `--zk` tags, which change only the identity,
and the `--zk` coin tree), followed by `Zk.shapeOk`. From those two accepts, `maskedTable_of_setupHidden` gives the
deployed masked table of the statement (`SampleSetupZKH.table`, with the pads code `Zk.verify` reads), over the statement
the plain chain reads (`stmtOf t wf (regionsOf t)`), with a mask slot Δ and the regions avoid (`MaskSlot`) and at Flock
ZK's parameters (`TabZK.M1`, so its bound is at most `2^-203` by `TabZK.bound_le_m1`). `Masked/Setup.lean` reads it at
the executable's `Masked.setup` (`maskedTable_of_setup`).

`MaskRankOk`, the rank of the mask slot's weights at the claim points, is a property of the coins: the honest prover
refuses the coins where it fails (`Admits`), and soundness does not read it.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Flock FlockSoundness FlockSoundness.Model FlockSoundness.Discharge FlockSoundness.Discharge.ZkSession
open FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec FlockSoundness.Discharge.ZkHidden
open FlockSoundness.Discharge.Composed FlockSoundness.Refine

local notation "𝔽" => FlockLevel3.GF128

variable {n mPts : ℕ} {I : Exec.Inputs} {S : Finset (Fin n)} {d : Lean.Json}

/-- **A hidden-output `--zk` sample's masked table is at Flock ZK's parameters**: `Zk.schedule`'s schedule and `t_pad`
are Flock ZK's (`schedule_m1`), setupHidden's `checkInRange` bounds `k_log`, the region count and `m_pts`, and the inner
code's length and radius are those of `SampleSetupZK.tabAt_M1`. -/
theorem tableZKH_M1 (y : SampleSetupZKH I mPts S d) : y.table.M1 := by
  have hs := Hidden.setupHidden_spec' y.x.h
  obtain ⟨hk, hR, hp⟩ := (checkInRange_ok _ _ _).1 hs.inRange
  obtain ⟨h1, h2, -⟩ := schedule_spec y.hz
  obtain ⟨hsch, hpad⟩ := schedule_m1 y.hz
  have h0 : y.sch.k0 ≤ 35 := by
    have := y.hshape.2.2.1
    have hm := y.hmsch
    simp only [schedOf] at this hm
    omega
  obtain ⟨b, hb, hb13⟩ := innerN_pow (layOf y.x.st y.sch) (layLen_le h2 hk h0)
  have h8 : 8 * ((layOf y.x.st y.sch).len + Zk.K_PAD) ≤ innerN (layOf y.x.st y.sch) := by
    have := Nat.le_nextPowerOfTwo ((layOf y.x.st y.sch).len + Zk.K_PAD)
    rw [ZkExec.innerN, Zk.INNER_LOG_INV_RATE, show (2 : ℕ) ^ 3 = 8 by norm_num]
    omega
  have : NeZero ((layOf y.x.st y.sch).len + Zk.K_PAD) := ⟨by simp [Zk.K_PAD]⟩
  refine ⟨y.x.st.wideLeaf, y.x.st.m, h1, h2, hsch, hpad, rfl,
    ⟨hk, (by simpa [regionsOf] using hR : (regionsOf y.x.st).length ≤ 1024), (by rw [← y.x.hmPts, hs.mPts]; exact hp : mPts ≤ 64)⟩, ?_, rfl,
    relUDR_ge_m1 y.innerDom h8⟩
  show innerN (layOf y.x.st y.sch) ≤ 2 ^ 13
  rw [hb]
  exact Nat.pow_le_pow_right (by norm_num) hb13

/-- **Masked setup gives the masked table.** Where `setupHidden` accepts the `--zk` inputs at a sample `d` and its
statement `t` passes `Zk.shapeOk`, at untyped tags: the deployed masked table of `t`'s sample setup is over
`stmtOf t wf (regionsOf t)`, `t` has a mask slot Δ and the regions avoid, and the table is at Flock ZK's parameters. -/
theorem maskedTable_of_setupHidden (ht : I.tags.typed = false) {t : Stmt}
    (h : Stmt.setupHidden (zkTags I) I.circuitFile I.publicFile (zkCoins I) I.tables (some d) I.partition I.program =
      .ok t)
    (hz : Zk.shapeOk t = .ok ()) (hmPts : t.mPts = mPts) :
    ∃ y : SampleSetupZKH I mPts (∅ : Finset (Fin n)) d, y.x.st = t ∧ MaskSlot t ∧ y.table.M1 ∧
      y.table.S = stmtOf t (HiddenExec.setupHidden_wf h).1 (regionsOf t) := by
  have ht' : (zkTags I).typed = false := (zkTags_typed I).trans ht
  obtain ⟨⟨sch, tPad⟩, hsc⟩ := schedule_ok_of_shapeOk hz
  obtain ⟨sch₀, hf⟩ := fast100_of_schedule hsc
  obtain ⟨pop, -, hdr⟩ := HiddenExec.setupHidden_sampled h
  obtain ⟨D, hD, -⟩ := Layout.sampled_spec (c := { t.c with outPorts := #[] }) hdr
  obtain ⟨x, rfl⟩ := HiddenExec.sampleSetupH_of_setupHiddenU (I := zkInputs I) (S := (∅ : Finset (Fin n))) ht' h hf hD
    (fun u hu => absurd hu (Finset.notMem_empty u)) hmPts
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := zk_schedOK x.st _ _ x.wf.1 x.wf.2 x.hm hz hsc
  let y : SampleSetupZKH I mPts (∅ : Finset (Fin n)) d := ⟨x, _, _, hsc, h1, h2, h3, h4, h5, h6 _⟩
  exact ⟨y, rfl, ⟨maskSetup_of_setupHidden ht' h, FailClosed.avoidsMask_of_shapeOk x.wf.2 hz⟩, tableZKH_M1 y, rfl⟩

set_option maxHeartbeats 2000000 in
/-- **`Refusals.setup` at `--zk` passes `Zk.shapeOk` on every table it returns.** -/
theorem shapeOk_of_setup {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {count : ℕ} {sample partition : Option Lean.Json}
    {program : Option ByteArray} {plainTables : Bool} {spec : SessionSpec} {sts : Array Stmt}
    (h : Refusals.setup TemplateQuery.Desc.parse Program.decode true plainTables (ProvedScope.circuitOf tags cf tables)
      tags cf pf .empty coins tables count sample partition program none none none none none none #[] #[] #[] none
      (pure ()) (fun _ => pure ()) (fun _ => pure ()) = .ok (spec, sts)) :
    sts.forM Zk.shapeOk = .ok () := by
  unfold Refusals.setup at h
  split at h
  next r hr =>
    have hrs : r = (spec, sts) := by
      cases hs : (if sample.isSome = true then ProvedScope.sampleDesign true tags plainTables sample else Except.ok ()) with
      | error e => rw [hs] at h; cases h
      | ok u => rw [hs] at h; exact Except.ok.inj h
    subst hrs
    obtain ⟨_, _, hr⟩ := ebind_ok hr
    obtain ⟨_, _, hr⟩ := ebind_ok hr
    obtain ⟨r', hb, hr⟩ := ebind_ok hr
    dsimp only at hr
    obtain ⟨_, _, hr⟩ := ebind_ok hr
    obtain ⟨_, _, hr⟩ := ebind_ok hr
    obtain ⟨_, _, hr⟩ := ebind_ok hr
    simp only [↓reduceIte] at hr
    obtain ⟨u, hu, hr⟩ := ebind_ok hr
    obtain ⟨_, _, hr⟩ := ebind_ok hr
    cases hr
    exact hu
  next => cases h

end FlockArgument.Masked
