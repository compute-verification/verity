module

public import Proofs.Flock.Claims.Sampling.Select.Take
public import Proofs.Flock.Soundness.Discharge.Exec.SamplingDesignSample
public import Properties.Spot.Draw

/-! # A `subset` sample's units are below its population -/

@[expose] public section

namespace Flock.Bridge

open Properties.Spot.SecurityProofs (bind_ok bind_error onWith_take) in
/-- **A `subset` sample that ends holds units below the population**: `sampleUnits`' units are `Draw.subset`'s, the
values of a permutation that keeps `[0, n)` on `[0, k)`, and `k ≤ n` (`subset_spec`). -/
theorem sampleUnits_subset_lt {k n : ℕ} {src : ByteArray} {units : Array ℕ} {read : ℕ}
    (h : Spot.Draw.sampleUnits (.subset k) n src = .ok (units, read)) : ∀ x ∈ units, x < n := by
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
      obtain ⟨π, hk, hπ, hmem⟩ := FlockSoundness.Discharge.Exec.subset_spec hrun
      intro x hx
      obtain ⟨i, hi, rfl⟩ := (hmem x).1 hx
      exact hπ i (Nat.lt_of_lt_of_le hi hk)

end Flock.Bridge
