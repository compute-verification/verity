module

public import Definitions.System.Accounting.Network
public import Proofs.Slowdown.Secure

/-!
# The count at the links' capacity: the proof
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open ResourceAccounting Slowdown.Security

theorem CountAtCapacity : Guarantees.CountAtCapacity := by
  intro L E _ _ F hw M hM i j
  exact delivered_le_capacity F hw M hM i j

end Slowdown.SecurityProofs
