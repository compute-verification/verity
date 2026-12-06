module

public import Definitions.Model.Computation

/-!
# The amounts: what the subprotocols establish of a computation (trusted)

An amount is a number a subprotocol certifies of the computation at a window of the frame: bits of the declared
circuit held (`HeldAtLeast`), bits delivered in all (`DeliveredAtMost`), and work the declared circuit does
(`WorkAtLeast`). Each clause is a set of computations, reads the frame and nothing of the hardware, and is what one
subprotocol's guarantee concludes of an accepted run's computation. Each is a set of `Definitions.Model.Resources`
at its quantity.

Three more are about the registered inputs, which a block reads freely: bits of them held
(`RegisteredHeldAtLeast`) and delivered (`RegisteredDeliveredAtLeast`), and the bits outside them a server carries
across a cut (`CarriedAtMost`), which is what a memory wipe leaves. The held and the carried have a form at all but
`m` of the frame's windows (`RegisteredHeldAtLeastBut`, `CarriedAtMostBut`), which is what an audit pooled over the
windows establishes.
-/

@[expose] public section

open InferenceOnly

namespace Verity.Security

open Verity ResourceAccounting Finset

variable {L E : Type*}

section Clauses

variable [DecidableEq L] (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)

/-- **Memory's amount** at window `(i, j)`: the window's server holds at least `x_s` bits of the declared
circuit's gates at the cut that opens it (`Computation.holds`). -/
def HeldAtLeast (x_s : ℕ) : Set (Computation L E) := {M | x_s ≤ M.holds F i j M.declared}

/-- **Memory's amount at the registered inputs**, at window `(i, j)`: the window's server holds at least `x_s` bits
of the registered inputs at the cut that opens it. -/
def RegisteredHeldAtLeast (x_s : ℕ) : Set (Computation L E) := {M | x_s ≤ M.holds F i j M.registered}

/-- **What a server carries in**, at window `(i, j)`: across the cut that opens the window its server carries at
most `s` bits outside the registered inputs (`Computation.carries`). -/
def CarriedAtMost (s : ℕ) : Set (Computation L E) := {M | M.carries F i j M.registeredᶜ ≤ s}

/-- **Bandwidth's amount at the registered inputs**, at window `(i, j)`: during the window the links deliver to
its server at least `x_b` bits of the registered inputs, a bit counted at each tick it is read
(`Computation.delivered`). -/
def RegisteredDeliveredAtLeast (x_b : ℕ) : Set (Computation L E) :=
  {M | x_b ≤ M.delivered F i j M.registered}

/-- **The count** at window `(i, j)`: during the window the links deliver to its server at most
`y_b` bits in all (the network attester's count; every feasible computation is delivered at most what the server's
links carry). -/
def DeliveredAtMost (y_b : ℕ) : Set (Computation L E) := {M | M.delivered F i j univ ≤ y_b}

/-- **Work's amount** at window `(i, j)`: the declared circuit's gates do at least `x_w` work in the
window. -/
def WorkAtLeast (x_w : ℕ) : Set (Computation L E) :=
  {M | x_w ≤ M.run.A.work M.usage.π (M.window F i j ∩ M.declared)}

end Clauses

section Pooled

variable [DecidableEq L] (F : Frame L)

/-- **Memory's amount at the registered inputs, at all but `m` windows**: at each window of the frame but at most
`m`, the window's server holds at least `x_s` bits of the registered inputs at the cut that opens it. -/
def RegisteredHeldAtLeastBut (x_s m : ℕ) : Set (Computation L E) :=
  {M | ∃ bad : Finset (Fin F.n × Fin F.cuts.J), bad.card ≤ m ∧
    ∀ i j, (i, j) ∉ bad → M ∈ RegisteredHeldAtLeast F i j x_s}

/-- **What the servers carry in, at all but `m` windows**: at each window of the frame but at most `m`, across the
cut that opens it the window's server carries at most `s` bits outside the registered inputs. -/
def CarriedAtMostBut (s m : ℕ) : Set (Computation L E) :=
  {M | ∃ bad : Finset (Fin F.n × Fin F.cuts.J), bad.card ≤ m ∧ ∀ i j, (i, j) ∉ bad → M ∈ CarriedAtMost F i j s}

end Pooled

end Verity.Security
