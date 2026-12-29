module

public import Properties.Poub.Remote
import Proofs.Properties.Poub.Remote.Bisect
import Proofs.Flock.SpotFlock.SampleBelow
import Proofs.Flock.Claims.Sampling.Select.SecondUnits
import Proofs.Flock.Claims.Sampling.Select.Below

/-!
# The window's samples (`SampleIsSubset`)

A window's sample is the proof system's draw on its sample's coins (`Spot.Draw.sampleUnits`'s subset law), which, when
it ends, is `k` distinct units below `U` (`sampleUnits_subset_spec`), and `receiptSample` maps each to its receipt by the
passes' running ends (`locate`).
-/

@[expose] public section

open Poub

namespace Properties.Poub

/-! ## The samples -/

theorem sampleIsSubset : SampleIsSubset := by
  intro samples coin lengths sampled h
  unfold receiptSample receiptSampleRead at h
  dsimp only at h
  have hP := prefixSums_fold (fun n => n) lengths
  simp only [List.map_id'] at hP
  generalize (lengths.foldl (fun (acc : Array Nat × Nat) n => (acc.1.push (acc.2 + n), acc.2 + n)) (#[], 0)).1 = ends
    at h hP
  have htotal := back_getD_of_prefix hP
  rw [htotal] at h
  by_cases hk0 : min samples lengths.toList.sum = 0
  · rw [if_pos hk0] at h
    replace h := (Option.some.inj h).symm
    subst h
    exact ⟨#[], Or.inl ⟨hk0, rfl⟩, rfl, by simpa using hk0.symm, fun k hk => absurd hk (by simp),
      fun k₁ _ h₁ => absurd h₁ (by simp)⟩
  rw [if_neg hk0] at h
  cases hu : Spot.Draw.sampleUnits (.subset (min samples lengths.toList.sum)) lengths.toList.sum coin with
  | error e =>
    rw [hu] at h
    cases h
  | ok x =>
    obtain ⟨us, read⟩ := x
    rw [hu] at h
    change some _ = some sampled at h
    replace h := (Option.some.inj h).symm
    obtain ⟨hsize, hnodup, hlt⟩ := sampleUnits_subset_spec hu
    have hdsize : sampled.size = us.size := by rw [h]; simp
    have hk : ∀ k (hk : k < sampled.size), sampled[k].1 < lengths.size ∧ sampled[k].2 < lengths[sampled[k].1]! ∧
        receiptIndex lengths sampled[k].1 sampled[k].2 = us[k]! := by
      intro k hk
      have huk : us[k]! < lengths.toList.sum := by
        rw [getElem!_pos us k (by omega)]
        exact hlt _ (Array.getElem_mem_toList _)
      obtain ⟨hi, hlo, hhi, hoff⟩ := locate hP _ huk
      have hd : sampled[k] = (bisectRight ends us[k]!,
          us[k]! - (if bisectRight ends us[k]! = 0 then 0 else ends[bisectRight ends us[k]! - 1]!)) := by
        subst h
        simp [getElem!_pos us k (by simpa using hk)]
      rw [hd]
      simp only [Array.length_toList] at hi
      refine ⟨hi, ?_, ?_⟩
      · rw [hoff]
        have : lengths[bisectRight ends us[k]!]! = lengths.toList[bisectRight ends us[k]!]! := by
          rw [getElem!_pos lengths _ hi, getElem!_pos lengths.toList _ (by simpa using hi)]
          simp
        rw [this]
        omega
      · simp only [receiptIndex]
        rw [hoff]
        omega
    refine ⟨us, Or.inr ⟨Nat.pos_of_ne_zero hk0, read, hu⟩, hdsize, hsize, hk, fun k₁ k₂ h₁ h₂ heq => ?_⟩
    have e₁ := (hk k₁ h₁).2.2
    have e₂ := (hk k₂ h₂).2.2
    rw [heq] at e₁
    rw [e₁, getElem!_pos us k₁ (by omega), getElem!_pos us k₂ (by omega)] at e₂
    have : us.toList[k₁]'(by simp; omega) = us.toList[k₂]'(by simp; omega) := by simpa using e₂
    exact (List.Nodup.getElem_inj hnodup).1 this

end Properties.Poub
