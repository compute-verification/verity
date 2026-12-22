import evidence.Examples.Rounds.Declaration
import security.Proofs.Finite

set_option autoImplicit false
namespace Rounds.Examples.Declaration
open Verity

/-- Each history fixes a declaration before sampling. Count a positive
    verdict with at least two incorrect chains as a failure. Given the
    one-repetition bounds, including after every successful first transcript,
    the policy bounds failures by 896 out of 1024 across all histories. -/
theorem uniform {H : Type} (histories : List H) (d : H → Message)
    (first : H → Nat → Prop) (failure : H → Nat × Nat → Prop)
    (requires : ∀ h p, failure h p → policy (d h) = true ∧ first h p.1)
    (before : ∀ h, policy (d h) = true → hits (List.range 32) (first h) ≤ maxPositive (d h))
    (after : ∀ h r, first h r → again (d h) = true →
        hits (List.range 32) (fun s => failure h (r,s)) ≤ maxPositive (d h)) :
    hits (histories.flatMap fun h =>
      ((List.range 32).flatMap fun r => (List.range 32).map (Prod.mk r)).map (Prod.mk h))
      (fun x => failure x.1 x.2) ≤ histories.length * 896 := by
  refine hits.sequential histories _ (fun h => policy (d h) = true) _
    List.countP_le_length (fun w yes => (requires _ _ yes).1) ?_
  intro h ok
  have initial := before h ok
  have prior := fun w yes => (requires h w yes).2
  by_cases extra : again (d h) = true
  · refine Nat.le_trans (hits.sequential _ _ _ _ initial prior (fun r hr => after h r hr extra)) ?_
    exact of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2
  · have small : maxPositive (d h) ≤ 28 := by simpa [again] using extra
    refine Nat.le_trans (hits.sequential _ _ _ _ initial prior (l := 32) ?_)
      (Nat.mul_le_mul_right 32 small)
    intro r _
    exact Nat.le_trans List.countP_le_length (Nat.le_of_eq List.length_range)

end Rounds.Examples.Declaration
