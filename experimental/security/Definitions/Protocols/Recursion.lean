import security.Definitions.Finite
import verity.protocols.Message

set_option autoImplicit false
namespace Verity.Security

/-- At one scheduled challenge, before is absent exactly when the request
    is not reached. Otherwise it records the information already available
    to the prover and the messages already fixed. Count all continuations
    of that history, including subsequent failures. -/
def PublicCoins {Run H : Type} (runs : List Run) (width : Nat)
    (before : Run → Option H) (message : Run → Option (List Bool)) : Prop :=
  ∀ h (r : Bits width),
    hits runs (fun w => before w = some h ∧ message w = some (List.ofFn r)) * 2^width =
    hits runs (fun w => before w = some h)

end Verity.Security
