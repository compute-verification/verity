import Proofs.Flock.Argument.Masked.Sources.Lig.Lane
import Proofs.Flock.Argument.Masked.Final.L0
import Proofs.Flock.Argument.Masked.Final.Pads

/-!
# SHVZK of the masked argument at Core's run

`Masked/Point.lean`'s headlines take four statements about the honest session and the reading's session at every
`ZkTab` of `t`. All four hold:

* `sessionZ`: the two sessions send the same bodies (`SessionZ`), from the source's commitments `srcCommitZ`, the
  PIOP's values `srcPiopZ`, the opening's `srcLigZ` and the inner proof's `srcInnerZ` (`sessionZ_of_sources`).
* `prefixZ` (`Masked/Stops.lean`): a run's early bodies are its stopped run's (`PrefixZ`).
* `stopZ` (`Masked/Stops.lean`): at a seen throw neither sends on and neither returns (`StopZ`).
* `finZ`: with no refusal seen the two return the same (`FinZ`), from the opening's values, level 0's opened rows and
  salts `repL0Z` and the pads' opened columns and salts `repPadsZ` (`finZ_of`).

**`shvzk_of_masked_fitted`** is SHVZK of the masked argument at Core's run for a fitted masked session within `εZk t`,
with no premise; **`shvzk_of_masked_fitted_key`** within `2^-128` under `hash-derived-key`.
-/

set_option autoImplicit false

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

/-- **The two sessions send the same bodies**: `SessionZ` from its four sources. -/
theorem sessionZ (z : ZkHidden.ZkTab t) : SessionZ s t z :=
  sessionZ_of_sources z (srcPiopZ z) (srcLigZ z) (srcInnerZ z)

/-- **The two sessions return the same**: `FinZ` from the opening's values, level 0's opening and the pads'. -/
theorem finZ (z : ZkHidden.ZkTab t) : FinZ s t z :=
  finZ_of (srcLigZ z) (repL0Z z) (repPadsZ z)

/-- **The four parts** of the refinement at Core's answers, at a `ZkTab`. -/
theorem partsZ (z : ZkHidden.ZkTab t) : SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z :=
  ⟨sessionZ z, prefixZ z, stopZ z, finZ z⟩

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, within `εZk t = 2·nPreZk t·δ₁`**, for
the refusing honest prover `honestReplyZkR` and the one simulator `simZk (readingZk s t Tz) w0`
(`shvzk_masked_fitted_parts` at `partsZ`). -/
theorem shvzk_of_masked_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (εZk t)) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_parts h hT hc
  exact ⟨t, hs, Tz, hK partsZ⟩

/-- **Within `2^-128` under `hash-derived-key`** (`shvzk_masked_fitted_parts_key` at `partsZ`). -/
theorem shvzk_of_masked_fitted_key (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96) {p : Plain.Profile}
    {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_parts_key hKey h hT hc
  exact ⟨t, hs, Tz, hK partsZ⟩

end FlockArgument.Masked
