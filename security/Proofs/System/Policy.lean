module

public import Proofs.Model.Argument
public import Definitions.System.Policy
public import Proofs.Core.Game.Draw

/-!
# The policy: the proof

`PolicyComplies` holds with no error: where the verifier accepts the circuit the developer declares, the
computation's declared circuit is that circuit.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

theorem PolicyComplies : Guarantees.PolicyComplies := by
  intro L E α I policy declared h P
  exact sound_of_imp _ fun a (ha : policy (declared a)) => show policy (I.circuit P a).declaredCircuit from h P a ▸ ha

end Slowdown.SecurityProofs
