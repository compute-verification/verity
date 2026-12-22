import Proofs.Flock.Chain.Sound
import Proofs.Flock.Soundness.Accounting.Numbers

/-!
# The oracle term at the deployed schedule

`tableError`, the oracle-level part of every error in this chain, is at most `2^-205` at `fast100` for every
`m` in `22 … 35` and every statement shape in range (`tableError_le_of_le_33`, `tableError_le_of_34_35`). The
other terms of `soundError` are functions of the prover: the rewinding terms read its collision
probabilities `adv₀` and `advR`, and `SelfClash` its probability of opening one position twice differently.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game

/-- **The oracle term is at most `2^-205`** at the deployed schedule. -/
theorem tableError_le (S : Statement) {sch : Schedule} (hsch : fast100 S.m = some sch) (mPts : ℕ)
    (hst : (S.shape mPts).InRange) : tableError sch (S.shape mPts) ≤ (2 : ℝ) ^ (-(205 : ℝ)) := by
  have hm : 22 ≤ S.m ∧ S.m ≤ 35 := by
    by_contra hc
    have : fast100 S.m = none := by
      unfold fast100
      split <;> simp_all
    simp_all
  rcases Nat.lt_or_ge S.m 34 with h | h
  · exact tableError_le_of_le_33 hm.1 (by omega) hsch _ hst
  · exact tableError_le_of_34_35 h hm.2 hsch _ hst

end FlockChain
