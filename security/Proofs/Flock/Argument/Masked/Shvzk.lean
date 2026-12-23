import Proofs.Flock.Argument.Masked.Sources.Lig.Lane
import Proofs.Flock.Argument.Masked.Final.L0
import Proofs.Flock.Argument.Masked.Final.Pads

/-!
# SHVZK of the masked argument at Core's run

`Masked/Point.lean`'s law takes four statements about the honest session and the reading's session at every `ZkTab` of
`t`. All four hold:

* `sessionZ`: the two sessions send the same bodies (`SessionZ`), from the source's commitments `srcCommitZ`, the
  PIOP's values `srcPiopZ`, the opening's `srcLigZ` and the inner proof's `srcInnerZ` (`sessionZ_of_sources`).
* `prefixZ` (`Masked/Stops.lean`): a run's early bodies are its stopped run's (`PrefixZ`).
* `stopZ` (`Masked/Stops.lean`): at a seen throw neither sends on and neither returns (`StopZ`).
* `finZ`: with no refusal seen the two return the same (`FinZ`), from the opening's values, level 0's opened rows and
  salts `repL0Z` and the pads' opened columns and salts `repPadsZ` (`finZ_of`).

**`shvzk_of_masked_fitted`**: SHVZK of the masked argument at Core's run for a fitted masked session, within
`2·nPreZk t·δ` at every `δ` at which hm96 hides at the pinned key. **`shvzk_of_masked_fitted_key`**: within `2^-128`
under `hash-derived-key` (hm96 hides at `2^-193` there). The pinned key's own gap `δ₁` (`hm96Hiding_gap`) is not
bounded in this tree, so without that premise the error is not a number.

What they say. At every challenge `c` (Core's first message and every coin, universally quantified) and every witness
`w` satisfying `t` (`Traced t w`), Core's whole history against the honest prover, over the uniform tape window, is
within the error in total variation of the simulator's output at `c`. The simulator is `simZk (readingZk s t y.table)
w0`: it reads the setting, `t`, `c`, the table `y.table` of the public sample setup `y`, its own uniform draw and an
arbitrary constant `w0`.

What they do not say.

* The honest prover is `honestReplyZkR`: the analysis's session `FlockComplete.sessionPZk` replying at Core's
  positions, refusing after an outer coin `1`. No theorem here equates the deployed prover's frames
  (`Flock.ZkServer`, `flock-circuit --zk`) with it; the tape is uniform over the model's cell.
* No fitted setting and no witness satisfying its statement is exhibited in Lean: that `Masked.fitted` returns and
  that `Traced t w` holds at some `w` are observed only by running the executable. With no such `w` the statement is
  empty.
* One table of the plain tag class (`count ≤ 1`, `PlainTags`); a refusal is no message, not the deployed error text.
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

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, within `2·nPreZk t·δ` where hm96 hides
at `δ`**, for the refusing honest prover `honestReplyZkR` and the one simulator `simZk (readingZk s t y.table) w0`, at
the table of the public sample setup `y` (`shvzk_masked_fitted_at`, its law by `lawZk_of_parts` at `partsZ`). -/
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

/-- **Within `2^-128` under `hash-derived-key`**: `shvzk_of_masked_fitted` at `δ = 2^-193`, the table's at most `2^64`
pre-final leaves proved (`nPreZk_le_of_fitted`, `εKey_le`). -/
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
