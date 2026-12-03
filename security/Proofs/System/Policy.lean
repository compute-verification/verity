module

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
  intro L E α g world policy declared h
  exact sound_of_imp g fun a (ha : policy (declared a)) => show policy (world a).declaredCircuit from h a ▸ ha

end Slowdown.SecurityProofs
