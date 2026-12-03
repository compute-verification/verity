module

public import Definitions.System.Accounting.Network
public import Proofs.Slowdown.Secure
public import Proofs.Core.Game.Draw

/-!
# The count: the proofs

`CountAtCapacity` is `delivered_le_capacity`, and `CountDelivered` reads the amount off the attester's record.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

theorem CountAtCapacity : Guarantees.CountAtCapacity := by
  intro L E _ _ F hw M hM i j
  exact delivered_le_capacity F hw M hM i j

theorem CountDelivered : Guarantees.CountDelivered := by
  intro L E _ α I F i j accept y error h P
  exact Sound.mono (h P) (fun _ ha => ha)
    (fun a (ha : (I.circuit P a).delivered F i j Finset.univ = y a) => le_of_eq ha) le_rfl

end Slowdown.SecurityProofs
