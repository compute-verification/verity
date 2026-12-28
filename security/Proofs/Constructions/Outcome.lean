import CoreProtocol.Protocol

/-! The deployed interface's outcome as the verifier's bit, read by every construction whose last test
    is a deployed check. -/

set_option autoImplicit false

namespace Verity.Constructions

/-- An outcome's bit. -/
def accepted {P Q : Type} : Core.Outcome P Q → Bool
  | .accept .. => true
  | _ => false

theorem accepted_iff {P Q : Type} {o : Core.Outcome P Q} : accepted o = true ↔ ∃ x y, o = .accept x y := by
  cases o <;> simp [accepted]

end Verity.Constructions
