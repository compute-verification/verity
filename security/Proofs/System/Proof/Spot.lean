module

public import Definitions.System.Proof.Spot
public import Proofs.Model.Argument
public import Proofs.Spot.Sampling.Extraction

/-!
# SPOT: the proof

`ProofsDeclared` is the sampling layer's count curve (`Spot.Sampling.extraction_audit_count`) at `B + 1`, read
over the run (`Played`): a computation that computes the proof blocks correct in a committed transcript with at
most `B` incorrect ones is in `DeclaredBut F d B`.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Verity.Game ResourceAccounting Slowdown.Security Spot.Sampling

universe v

theorem ProofsDeclared : Guarantees.ProofsDeclared := by
  intro L E _ α I F d D Reg session A view B εks εbind hks hbind htie
  refine Verity.SecurityProofs.Played I _ id Set.univ _ _ (fun σ _ => (A.incorrect (A.committedOf σ)).card ≤ B)
    (proofs F d D view B εks εbind) htie (fun σ _ => ?_) fun σ _ _ hle M hM => ⟨_, hle, hM⟩
  exact (prob_mono (fun o ho => ⟨ho.1, Nat.lt_of_not_le ho.2⟩) _ _).trans
    (extraction_audit_count A hks hbind (B + 1) σ)

end Slowdown.SecurityProofs
