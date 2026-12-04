module

public import Definitions.System.Verdict
public import Proofs.Model.Argument

/-!
# The verifier's verdict: the proof

The run against a strategy has the value of the strategy's play (`Game.value_against`), and a circuit outside the
sets is a claim that fails (`ClaimsComputed`).
-/

@[expose] public section

namespace Verity.SecurityProofs

open scoped ENNReal

theorem VerdictEnforces : Guarantees.VerdictEnforces := by
  intro β A C g S accept holds error δ circuit D hS hC P
  change Game.value _ (g.against P.1) ≤ δ
  rw [Game.value_against]
  refine ((Game.prob_mono (fun o ho => ⟨ho.1, ?_⟩) g P.1).trans (hS P.1)).trans P.2
  by_contra hall
  exact ho.2 fun a ha => hC P.1 o a ha (by_contra fun hn => hall ⟨a, ha, hn⟩)

end Verity.SecurityProofs
