import PlainFlock

/-! The statement is the parent's input even if a round changes its local
    copy. Only the local history enters the proof check. The implication
    from that check to the claim remains specific to the construction. -/
set_option autoImplicit false
namespace Verity.Flock
open Party

theorem establishes_claim {O : Inputs} {S W : Type} {rounds : List (Round O S W)}
    {check : S → History → Bool} {claim : S → Prop} {request : Option S}
    {m : (exchange rounds).order.Seen verifier}
    (sound : ∀ s, request = some s →
      check s ((exchange rounds).result verifier s m).2 = true → claim s) :
    establishes (protocol rounds check).verify claim request m :=
  fun s eq one => sound s eq (Bool.and_eq_true_iff.mp one).2

end Verity.Flock
