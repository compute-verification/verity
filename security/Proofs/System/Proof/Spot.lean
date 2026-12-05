module

public import Definitions.System.Proof.Spot
public import Proofs.Model.Argument
public import Proofs.Spot.Sampling.Extraction

/-!
# SPOT: the proof

`ProofsDeclared` is the sampling layer's count curve (`Spot.Sampling.extraction_audit_count`) at `B + 1`, at each
value of the other parts' coins: a computation outside `DeclaredBut F d B` that computes the proof blocks correct in
the committed transcript has more than `B` incorrect ones.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Verity.Game ResourceAccounting Slowdown.Security Spot.Sampling

universe v

theorem ProofsDeclared : Guarantees.ProofsDeclared := by
  intro L E _ α I F d D Reg session A view B εks εbind hks hbind htie P
  obtain ⟨Ξ, _, _, σ, out, hrun, hc⟩ := htie P
  change Game.value (fun a => (view a).1 = true ∧ ¬ I.circuit P a ∈ DeclaredBut F d B) (I.run P) ≤ _
  rw [hrun]
  refine (avg_mono fun ξ => ?_).trans (avg_const _).le
  refine (prob_mono (fun o ho => ?_) _ _).trans (extraction_audit_count A hks hbind (B + 1) (σ ξ))
  rw [(hc ξ o).1] at ho
  exact ⟨ho.1, Nat.lt_of_not_le fun hle => ho.2 ⟨_, hle, (hc ξ o).2⟩⟩

end Slowdown.SecurityProofs
