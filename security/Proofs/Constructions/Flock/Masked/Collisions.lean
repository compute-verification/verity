import Proofs.Constructions.Flock.Table.Collisions
import Proofs.Flock.Masked.KnowledgeSound
import Proofs.Flock.Soundness.Discharge.ZkLink.StrictZ

/-!
# The masked table's prover terms as collision finders

`knowledgeError_le_found`: the masked knowledge error with every prover term replaced by the probability that a named
finder, built from the prover, outputs a collision of the Merkle hash. No assumption on the hash.
-/

namespace FlockArgument.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.StrictCR
open FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkSession Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

/-- The masked knowledge error with every prover term replaced by its finder's collision probability. -/
theorem knowledgeError_le_found (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (σ : Strategy (maskedTable A Hs T)) :
    knowledgeError A Hs T runs σ ≤
      T.bound.toReal +
        ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 T.sch.levels.length,
          Real.sqrt (2 ^ (lvOf T.sch ℓ).logLen * (lvOf T.sch ℓ).queries *
            found Hs.H (advRSFinderZ A Hs T [] [] (σ.1 0) r ℓ σ.2)) +
        ∑ r ∈ Finset.range 2, Real.sqrt (T.N * T.N * found Hs.H (advPadsSFinderZ A Hs T [] [] (σ.1 0) r σ.2)) +
        ∑ r ∈ Finset.range 2, Real.sqrt (found Hs.H (advTauSFinderZ A Hs T [] [] (σ.1 0) r σ.2)) +
        found Hs.H (selfSFinderZ A Hs T [] [] (σ.1 0) σ.2) +
        (runs * found Hs.H (adv₀SFinderZ A Hs T [] [] (σ.1 0) σ.2) +
          2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * runs)) := by
  unfold knowledgeError epsSZ
  refine add_le_add (add_le_add (add_le_add (add_le_add (add_le_add le_rfl
      (Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun ℓ _ => Real.sqrt_le_sqrt
        (mul_le_mul_of_nonneg_left (advRSZ_le_finder A Hs T [] [] (σ.1 0) r ℓ σ.2) (by positivity))))
      (Finset.sum_le_sum fun r _ => Real.sqrt_le_sqrt
        (mul_le_mul_of_nonneg_left (advPadsSZ_le_finder A Hs T [] [] (σ.1 0) r σ.2) (by positivity))))
      (Finset.sum_le_sum fun r _ => Real.sqrt_le_sqrt (advTauSZ_le_finder A Hs T [] [] (σ.1 0) r σ.2)))
    (selfSZ_le_finder A Hs T [] [] (σ.1 0) σ.2))
    (add_le_add (mul_le_mul_of_nonneg_left (adv₀SZ_le_finder A Hs T [] [] (σ.1 0) σ.2) (by positivity)) le_rfl)

theorem knowledgeError_nonneg (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (σ : Strategy (maskedTable A Hs T)) : 0 ≤ knowledgeError A Hs T runs σ := by
  have h0 : 0 ≤ adv₀SZ A Hs T [] [] (σ.1 0) σ.2 := by
    unfold adv₀SZ expect₂
    exact expect_nonneg (fun _ => expect_nonneg (fun _ => ind_nonneg _ _) _ _) _ _
  have := epsSZ_nonneg A Hs T [] [] (σ.1 0) σ.2
  unfold knowledgeError
  positivity

end FlockArgument.Masked
