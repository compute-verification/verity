module

public import CoreProtocol.Protocol

/-! The deployed interface's outcome as the verifier's bit, read by every construction whose last test
    is a deployed check. -/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions

/-- An outcome's bit. -/
def accepted {P Q : Type} : Core.Outcome P Q → Bool
  | .accept .. => true
  | _ => false

end Verity.Constructions
