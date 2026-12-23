import Proofs.Flock.Argument.Masked.Assemble
import Proofs.Flock.Argument.Masked.Sources.Inner
import Proofs.Flock.Argument.Masked.Sources.Lig.Lane

/-!
# SHVZK of the masked argument at Core's run, from the final return

`Masked/Point.lean`'s headlines take four statements about the honest session and the reading's session at every
`ZkTab` of `t`. Proved: `SessionZ` (`sessionZ`: the commitments `srcCommitZ`, the PIOP's values `srcPiopZ`, the
opening's `srcLigZ` and the inner proof's `srcInnerZ`, assembled by `sessionZ_of_sources`), `PrefixZ` (`prefixZ`) and
`StopZ` (`stopZ`). Open: the final return `FinZ`.

* `sessionZ`: the two sessions send the same bodies.
* `partsZ_of_fin`: the four parts from `FinZ`.
* **`shvzk_masked_fitted_fin`**, **`shvzk_masked_fitted_fin_key`**: the headlines at `FinZ`.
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

/-- **The four parts from the final return.** -/
theorem partsZ_of_fin {z : ZkHidden.ZkTab t} (h : FinZ s t z) :
    SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z :=
  ⟨sessionZ z, prefixZ z, stopZ z, h⟩

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, within `εZk t`, at `FinZ`**
(`shvzk_masked_fitted_parts`). -/
theorem shvzk_masked_fitted_fin {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts,
        (∀ z : ZkHidden.ZkTab t, FinZ s t z) →
        ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (εZk t)) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_parts h hT hc
  exact ⟨t, hs, Tz, fun hO => hK fun z => partsZ_of_fin (hO z)⟩

/-- **Within `2^-128` under `hash-derived-key`, at `FinZ`** (`shvzk_masked_fitted_parts_key`). -/
theorem shvzk_masked_fitted_fin_key (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96) {p : Plain.Profile}
    {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts,
        (∀ z : ZkHidden.ZkTab t, FinZ s t z) →
        ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_parts_key hKey h hT hc
  exact ⟨t, hs, Tz, fun hO => hK fun z => partsZ_of_fin (hO z)⟩

end FlockArgument.Masked
