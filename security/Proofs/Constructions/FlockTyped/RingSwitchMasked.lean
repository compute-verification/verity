import Proofs.Constructions.FlockTyped.RingSwitchPhase
import Proofs.Constructions.FlockTyped.MaskedLaw

/-! The ring switch behind the pads: its slices are numbers of E, so only the claims' values are forms, and its check
at the true pads is the check in the clear on the values they stand for. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {F : Type} [Field F] {k : ℕ}

/-- **The ring switch's check behind the pads.** Run on claims whose values are forms in the pads, its total and its
    equations, at the pads, are those of the same check run on the values they stand for, and its basis is the same. -/
theorem masked_checkRingSwitch (p : Packing F) (S : Constraints) (cs : Fin S.claims → Claim F (Affine F k) S)
    (m : RingSwitchResponse F S) (c : RingSwitchCoins F S) (h : Fin k → F) :
    let r := checkRingSwitch p S cs m c
    let r' := checkRingSwitch p S (fun i => (⟨(cs i).value.eval h, (cs i).skip, (cs i).point⟩ : Claim F F S)) m c
    r.1.total.eval h = r'.1.total ∧ r.1.basis = r'.1.basis ∧ r.2.map (fun e => (e.1.eval h, e.2.eval h)) = r'.2 := by
  refine ⟨?_, by rw [checkRingSwitch_eq, checkRingSwitch_eq]; rfl, ?_⟩
  · simp only [checkRingSwitch_eq, eval_hadd]
    exact congrArg (· + _) (eval_zero h)
  · simp only [checkRingSwitch_eq, List.map_map]
    refine List.map_congr_left fun i _ => ?_
    simp only [Function.comp_apply, switchEquation, eval_hadd]
    rw [show (Sent.zero F : Affine F k) = 0 from rfl, eval_zero, sent_zero]
    rfl

end Constructions.FlockTyped
