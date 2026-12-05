module

public import Definitions.System.Proof.Recursion
public import Proofs.Model.Argument

/-!
# Recursion and the ZK server: the proof

`ReleaseDeclared` is `Stands` at the sampled audit.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

universe v

theorem ReleaseDeclared : Guarantees.ReleaseDeclared := by
  intro L E _ α I F d D view B εks εbind κ release hrel henf
  exact Verity.SecurityProofs.Stands I _ release κ hrel henf

end Slowdown.SecurityProofs
