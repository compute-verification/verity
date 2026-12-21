import verity.protocols.policy.Inference
import security.Definitions.Protocols.Policy

namespace Verity.Properties
/-- What a successful invocation of the executable block check entails.
    The registered values must agree separately. -/
def Policy {Op : Nat → Type} {n : Nat} (D : CircuitDescription Op)
    (registered : D.Gate → Bool) (blockOf : D.Gate → Fin n) (c k : Nat) : Prop :=
  D.policy registered blockOf c k = true →
  Security.Within D (fun g => registered g = true) blockOf c k
end Verity.Properties
