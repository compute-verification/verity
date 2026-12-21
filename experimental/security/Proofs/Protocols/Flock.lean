import security.Properties.Flock

namespace Verity.Properties
open Party
theorem flock {O Y : Inputs} {S W : Type} (r : Protocol O (Parties S W) Y)
    (check : S → r.order.Seen verifier → Bool) (claim : S → Prop)
    (s : S) (m : r.order.Seen verifier) : Flock r check claim s m :=
  fun h ok => ⟨s,rfl,h (Bool.and_eq_true_iff.mp ok).2⟩
end Verity.Properties
