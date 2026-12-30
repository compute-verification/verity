module

public import Proofs.Constructions.Flock.Masked.Final

/-!
# Special honest-verifier zero knowledge of masked Flock at Core's run

`shvzk_of_masked_fitted`, about the distribution of the whole history over the honest prover's tape at each fixed first
message and coins: within `2·nPreZk t·δ` where hm96 hides at `δ`. No theorem equates the deployed prover's frames with this honest prover.
-/

@[expose] public section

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

/-- `LawZk` at a fitted masked setting's `ZkTab`: at each reply position the honest prover has not stopped by, the two
sessions send one message, by their agreement before a refusal (`sessionZ`, `finZ`) and their stop at a throw. -/
theorem lawZk (hc : CtxZ s t) {mPts : ℕ} {Tz : TabZK 𝔽 mPts} (z : ZkHidden.ZkTab t) (hm : t.mPts = mPts)
    (hz : HEq z.table Tz) : LawZk s t Tz := by
  subst hm
  obtain rfl := eq_of_heq hz
  obtain ⟨hp, hw⟩ := hc.points
  have hL : 2 ≤ s.schedule.plan.length := by
    obtain ⟨sch, tPad, -, -, -, hplan⟩ := hc.plan
    simp [hplan, planZk, replayCoins_toList]
  have hN := rounds_length (s := s)
  refine lawZk_of_msgs hp hw hc.sendsFit z fun w hwt c cell nonce k hk hst =>
    (msgsOfRun_congr hp hw nonce hk (fun i hi => ?_) fun hk5 => ?_).symm
  · by_cases hR : RefBeforeZ s t c.2 i
    · rcases hR with ⟨q, hq, hpos, hO⟩ | hR
      · refine absurd ⟨q, hq, ?_, hO⟩ hst
        cases i <;> simp only [ansPos, outerPos] at hi ⊢ <;> omega
      · rw [(cut_stop hc z c w cell hR).1, (hon_stop hc c w cell hR).1]
    · have hiN : i ≤ (answerCounts s).length := by
        have := (List.getElem?_eq_some_iff.1 hk).1
        rw [turns_length] at this
        simp only [answerCounts, List.length_cons, List.length_map]
        cases i <;> simp only [ansPos] at hi ⊢ <;> omega
      rw [(prefixZ hc z c w cell i).1 hiN, (prefixZ hc z c w cell i).2, sessionZ hc z hwt c cell hR]
  · by_cases hR : RefBeforeZ s t c.2 (answerCounts s).length
    · rcases hR with ⟨q, hq, -, hO⟩ | hR
      · refine absurd ⟨q, hq, ?_, hO⟩ hst
        have : q * s.schedule.plan.length ≤ s.schedule.plan.length := by interval_cases q <;> simp
        simp only [outerPos, repAt]
        omega
      · rw [(cut_stop hc z c w cell hR).2, (hon_stop hc c w cell hR).2]
    · exact finZ hc z hwt c cell hR

/-- Special honest-verifier zero knowledge of masked Flock at Core's run, within `2·nPreZk t·δ` where hm96 hides at `δ`,
for the honest prover that refuses an outer coin `1` and one simulator that reads no witness. -/
theorem shvzk_of_masked_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : Witness (tabZk y.table t).S.m,
        ShvzkWithin t windowZk (honestReplyZkR sha512 s t) (viewZk s) (simZk (readingZk s t y.table) w0)
          (2 * (nPreZk t : ℝ≥0∞) * δ) := by
  obtain ⟨t, hs, y, hy, hK⟩ := shvzk_masked_fitted_at h hT hc
  obtain ⟨-, -, -, -, hM, -⟩ := maskedTable_of_setup (n := 0) hT hc hs
  refine ⟨t, hs, y, hy, fun hδ w0 => hK (fun w hw => ?_) hδ w0⟩
  obtain ⟨hst, -, hzk⟩ := masked_setupHidden hT hc hs
  obtain ⟨z, hm, hz⟩ := zkTab_of_sample y hy hzk hM.1 (setupHidden_whole hst) hw
  have ⟨_, H⟩ := CtxZ.of_fitted h hT hc
  exact lawZk ⟨H.built, hT, hc, hs⟩ z hm hz w hw

end FlockArgument.Masked
