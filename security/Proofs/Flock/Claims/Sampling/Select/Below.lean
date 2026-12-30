module

public import Proofs.Flock.Claims.Sampling.Select.Take
public import Proofs.Flock.Soundness.Discharge.Exec.SamplingDesignSample
public import Properties.Spot.Draw

/-! # A `subset` sample is `k` distinct units below its population -/

@[expose] public section

namespace Flock.Bridge

/-- A `subset k n` sample that ends holds `k` units. -/
theorem subset_size {k n : ℕ} {src : ByteArray} {D : Array ℕ} (h : Flock.Draw.subset k n src = some D) :
    D.size = k := by
  rw [Spot.Sampling.SampleExec.subset_eq] at h
  obtain ⟨sw, -, rfl⟩ := Option.map_eq_some_iff.1 h
  rw [(Spot.Sampling.SampleExec.qsort_perm _ _).size_eq, Array.size_map, Array.size_range]

end Flock.Bridge

namespace Properties.Spot.SecurityProofs

open FlockSoundness Spot.Sampling

/-- A `subset` sample that succeeds holds each index once, each below `n`. -/
theorem subset_nodup {k n : ℕ} {src : ByteArray} {D : Array ℕ} (h : Flock.Draw.subset k n src = some D) :
    D.toList.Nodup ∧ ∀ x ∈ D.toList, x < n := by
  obtain ⟨π, hkn, hπ, hmem⟩ := FlockSoundness.Discharge.Exec.subset_spec h
  have hsz := Flock.Bridge.subset_size h
  constructor
  · have hfin : D.toList.toFinset = (Finset.range k).image π := by
      ext x
      rw [List.mem_toFinset, Array.mem_toList_iff, hmem, Finset.mem_image]
      constructor
      · rintro ⟨i, hi, rfl⟩
        exact ⟨i, Finset.mem_range.2 hi, rfl⟩
      · rintro ⟨i, hi, rfl⟩
        exact ⟨i, Finset.mem_range.1 hi, rfl⟩
    have hcard : D.toList.toFinset.card = D.toList.length := by
      rw [hfin, Finset.card_image_of_injective _ π.injective, Finset.card_range, Array.length_toList, hsz]
    exact Multiset.coe_nodup.1 (Multiset.toFinset_card_eq_card_iff_nodup.1 (by rw [Multiset.coe_card]; exact hcard))
  · intro x hx
    obtain ⟨i, hi, rfl⟩ := (hmem x).1 (Array.mem_toList_iff.1 hx)
    exact hπ i (by omega)

end Properties.Spot.SecurityProofs

namespace Properties.Poub

open Properties.Spot.SecurityProofs (bind_ok bind_error onWith_take) in
/-- **A `subset` sample that ends is `k` distinct units below `n`**: `sampleUnits`' units are `Draw.subset`'s
(`Flock.Bridge.sampleUnits_subset_lt`'s reading), of size `k` (`subset_size`) and distinct (`subset_nodup`). -/
theorem sampleUnits_subset_spec {k n : ℕ} {src : ByteArray} {units : Array ℕ} {read : ℕ}
    (h : Spot.Draw.sampleUnits (.subset k) n src = .ok (units, read)) :
    units.size = k ∧ units.toList.Nodup ∧ ∀ x ∈ units.toList, x < n := by
  unfold Spot.Draw.sampleUnits at h
  cases hw : (Flock.Draw.drawWith (fun _ need => Spot.Draw.take src need) (.subset k) n).run 0 with
  | error e => rw [hw] at h; exact absurd h (by rw [bind_error]; simp)
  | ok y =>
    obtain ⟨r, read'⟩ := y
    rw [hw, bind_ok] at h
    obtain ⟨d, rfl⟩ : ∃ d, r = some d := by
      cases r with
      | none => exact absurd h (by simp [throw, throwThe, MonadExceptOf.throw])
      | some d => exact ⟨d, rfl⟩
    dsimp only at h
    obtain ⟨hd, -⟩ := Prod.mk.inj (Except.ok.inj h)
    subst hd
    unfold Flock.Draw.drawWith at hw
    dsimp only at hw
    rw [StateT.run_bind] at hw
    cases ho : (Flock.Draw.onWith (fun need => Spot.Draw.take src need)
        (2 * k * Flock.Draw.width n + 64) (Flock.Draw.subset k n)).run 0 with
    | error e => rw [ho] at hw; exact absurd hw (by rw [bind_error]; simp)
    | ok z =>
      obtain ⟨v, p⟩ := z
      obtain ⟨j, D, rfl, -, hst⟩ := onWith_take src _ (by omega) _ 0 _ _ ho
      obtain ⟨-, -, hrun, -⟩ := hst
      rw [ho, bind_ok, StateT.run_pure] at hw
      obtain ⟨h1, -⟩ := Prod.mk.inj (Except.ok.inj hw)
      obtain rfl := (Option.some.inj h1).symm
      exact ⟨Flock.Bridge.subset_size hrun, Properties.Spot.SecurityProofs.subset_nodup hrun⟩

end Properties.Poub

namespace Flock.Bridge

/-- **A `subset` sample that ends holds units below the population** (`sampleUnits_subset_spec`). -/
theorem sampleUnits_subset_lt {k n : ℕ} {src : ByteArray} {units : Array ℕ} {read : ℕ}
    (h : Spot.Draw.sampleUnits (.subset k) n src = .ok (units, read)) : ∀ x ∈ units, x < n :=
  fun x hx => (Properties.Poub.sampleUnits_subset_spec h).2.2 x (Array.mem_toList_iff.2 hx)

end Flock.Bridge
