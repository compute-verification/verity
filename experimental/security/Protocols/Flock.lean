import Semantics.PlainFlock

/-! The statement and the verifier's local transcript are fixed by the parent
    and the schedule. The check's implication remains construction-specific. -/
set_option autoImplicit false
namespace Verity.Flock
open Party

theorem establishes_claim {O Y : Inputs} {S W : Type}
    {rounds : Protocol O (Parties S W) Y}
    {check : S → rounds.order.Seen verifier → Bool} {claim : S → Prop} {request : Option S}
    {m : rounds.order.Seen verifier}
    (sound : ∀ s, request = some s → check s m = true → claim s) :
    establishes (protocol rounds check).verify claim request m :=
  fun s eq one => sound s eq (Bool.and_eq_true_iff.mp one).2

end Verity.Flock
