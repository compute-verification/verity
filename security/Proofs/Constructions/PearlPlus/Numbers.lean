import PouwPearlPlus.Credit

/-!
# PoUW, the published ε at concrete numbers of samples

`epsilon t 0 DELTA` is the share of the tickets the bound leaves to tiles that are not good when no sample is over its
inert-work bound, at `DELTA` = 1/100. The lists' configurations draw 3 samples
(`tools/verity/configurations/remote_list.toml`, `onsite_list.toml`: `samples = 3`). Each value is the deployed
function's, by kernel evaluation.
-/

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open PouwVerifier.PearlPlus

/-- One sample bounds almost nothing: ε is 99%. -/
theorem epsilon_one : epsilon 1 0 DELTA = 990000001 / 1000000000 := by decide +kernel

/-- The lists' three samples: ε is about 78.5%. -/
theorem epsilon_three : epsilon 3 0 DELTA = 784556532 / 1000000000 := by decide +kernel

/-- 44 samples bring ε under one tenth, and 43 do not. -/
theorem epsilon_tenth : epsilon 44 0 DELTA = 99371981 / 1000000000 ∧ epsilon 44 0 DELTA ≤ 1 / 10 ∧
    ¬ epsilon 43 0 DELTA ≤ 1 / 10 := by decide +kernel

/-- 90 samples bring ε under one twentieth, and 89 do not. -/
theorem epsilon_twentieth : epsilon 90 0 DELTA = 49881494 / 1000000000 ∧ epsilon 90 0 DELTA ≤ 1 / 20 ∧
    ¬ epsilon 89 0 DELTA ≤ 1 / 20 := by decide +kernel

/-- 44 samples of which 5 are on tiles over their bound, as in the honest prover's 16-tile run: ε is about 27.1%. -/
theorem epsilon_run : epsilon 44 5 DELTA = 271405671 / 1000000000 := by decide +kernel

end Verity.Constructions.PearlPlus
