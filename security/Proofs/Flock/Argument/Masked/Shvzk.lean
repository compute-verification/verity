import Proofs.Flock.Argument.Masked.Sources.Lig.Lane
import Proofs.Flock.Argument.Masked.Final.L0
import Proofs.Flock.Argument.Masked.Final.Pads

/-!
# Special honest-verifier zero knowledge of masked Flock at Core's run

`shvzk_of_masked_fitted`, about the distribution of the whole history over the honest prover's tape at each fixed first
message and coins: within `2·nPreZk t·δ` where hm96 hides at `δ`. `shvzk_of_masked_fitted_key`: within `2^-128` under
`hash-derived-key`. No theorem equates the deployed prover's frames with this honest prover.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The two sessions send the same bodies before a refusal is seen. -/
theorem sessionZ (z : ZkHidden.ZkTab t) : SessionZ s t z :=
  sessionZ_of_sources z (srcPiopZ z) (srcLigZ z) (srcInnerZ z)

/-- With no refusal seen the two sessions return the same. -/
theorem finZ (z : ZkHidden.ZkTab t) : FinZ s t z :=
  finZ_of (srcLigZ z) (repL0Z z) (repPadsZ z)

/-- The four parts `lawZk_of_parts` takes, at a `ZkTab`. -/
theorem partsZ (z : ZkHidden.ZkTab t) : SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z :=
  ⟨sessionZ z, prefixZ z, stopZ z, finZ z⟩

/-- Special honest-verifier zero knowledge of masked Flock at Core's run, within `2·nPreZk t·δ` where hm96 hides at `δ`,
for the honest prover that refuses an outer coin `1` and one simulator that reads no witness. -/
theorem shvzk_of_masked_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : Witness (tabZk y.table t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t y.table) w0) (StatClose (2 * (nPreZk t : ℝ≥0∞) * δ)) := by
  obtain ⟨t, hs, y, hy, hK⟩ := shvzk_masked_fitted_at h hT hc
  obtain ⟨-, -, -, -, hM, -⟩ := maskedTable_of_setup (n := 0) hT hc hs
  exact ⟨t, hs, y, hy, fun hδ w0 => hK (lawZk_of_parts h hT hc hs y hy hM partsZ) hδ w0⟩

/-- The same within `2^-128`, under the named assumption `hash-derived-key`. -/
theorem shvzk_of_masked_fitted_key (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96) {p : Plain.Profile}
    {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ w0 : Witness (tabZk y.table t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t y.table) w0) (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, y, hy, hK⟩ := shvzk_of_masked_fitted h hT hc
  refine ⟨t, hs, y, hy, fun w0 u => ?_⟩
  obtain ⟨S, hS, hcl⟩ := hK hKey w0 u
  exact ⟨S, hS, fun c w hw => (hcl c w hw).mono (εKey_le (nPreZk_le_of_fitted h hT hc hs))⟩

end FlockArgument.Masked
