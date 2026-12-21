import verity.Semantics.PlainFlock
import security.Definitions.Protocols.Flock

namespace Verity.Properties
open Party
/-- The parent supplies a resolved request. The cryptographic implication
    for the local check remains a premise. -/
def Flock {O Y : Inputs} {S W : Type} (rounds : Protocol O (Parties S W) Y)
    (check : S → rounds.order.Seen verifier → Bool) (claim : S → Prop)
    (s : S) (m : rounds.order.Seen verifier) : Prop :=
  (check s m = true → claim s) →
  Security.Proves (some s) claim ((Verity.Flock.protocol rounds check).verify s m = true)
end Verity.Properties
