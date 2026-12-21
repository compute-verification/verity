import verity.Semantics.SPOT
import security.Definitions.Protocols.SPOT

namespace Verity.Properties
/-- The reference statement has one common assignment for all sampled blocks. -/
def SPOT {I B T : Type} (ids : I → B) (opens correct : B → T → Prop) : Prop :=
  Verity.SPOT.sampled ids opens correct ↔ Security.Sampled ids opens correct
end Verity.Properties
