module

public import Definitions.Model.Amounts
public import Definitions.Model.Hardware

/-!
# Network: the bits that entered (trusted)

The count's amount is an upper bound: during a window the links deliver to its server at most `y` bits in all
(`DeliveredAtMost`). No subprotocol's guarantee concludes it yet: the network attester's guarantee is about its
record, and nothing ties the record to what the links deliver to a server (`Computation.delivered`). A deployment
takes the amount at the links' capacity, which every feasible computation meets (`CountAtCapacity`), and the bound on
training reads the smaller of the count and the capacity.
-/

@[expose] public section

namespace Slowdown.Guarantees

open ResourceAccounting Slowdown.Security

/-- **Every feasible computation meets the count at the links' capacity**: on a hardware `hw`, at every window of a
frame, the links deliver to the window's server at most `b ω` bits in all, `b` the most a server's links carry a
tick and `ω` the longest window. -/
def CountAtCapacity : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (hw : Hardware L E) (M : Computation L E), M ∈ H hw →
    ∀ (i : Fin F.n) (j : Fin F.cuts.J), M ∈ DeliveredAtMost F i j (F.b hw * F.ω)

end Slowdown.Guarantees
