import security.Definitions.Protocols.SPOT

namespace Verity.Security
/-- The child argument must establish the exact statement selected by
    its parent. A missing request cannot justify a positive verdict.
    The experiment separately bounds the trials on which this fails. -/
def Proves {S : Type} (request : Option S) (claim : S → Prop) (one : Prop) : Prop :=
  one → ∃ s, request = some s ∧ claim s

end Verity.Security
