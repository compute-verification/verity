module

public import Definitions.Model.Computation

/-!
# The amounts: what the subprotocols establish of a computation (trusted)

An amount is a number a subprotocol certifies of the computation at a window of the frame: bits of the declared
circuit held (`HeldAtLeast`) and delivered (`DeliveredAtLeast`), bits delivered in all (`DeliveredAtMost`), and work
the declared circuit does (`WorkAtLeast`). Each clause is a set of computations, reads the frame and nothing of the
hardware, and is what one subprotocol's guarantee concludes of an accepted run's computation. `A` is the four
together, at every window: the computations consistent with the amounts.

Two more are about the registered inputs, which a block reads freely: bits of them held (`RegisteredHeldAtLeast`),
and the bits outside them a server carries across a cut (`CarriedAtMost`), which is what a memory wipe leaves.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.Security

open Verity ResourceAccounting Finset

variable {L E : Type*}

section Clauses

variable [DecidableEq L] (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)

/-- **Memory's clause of `𝒜`** at window `(i, j)`: the window's server holds at least `x_s` bits of the declared
circuit's gates at the cut that opens it (`Computation.holds`). -/
def HeldAtLeast (x_s : ℕ) : Set (Computation L E) := {M | x_s ≤ M.holds F i j M.declared}

/-- **Memory's clause at the registered inputs**, at window `(i, j)`: the window's server holds at least `x_s` bits
of the registered inputs at the cut that opens it. -/
def RegisteredHeldAtLeast (x_s : ℕ) : Set (Computation L E) := {M | x_s ≤ M.holds F i j M.registered}

/-- **What a server carries in**, at window `(i, j)`: across the cut that opens the window its server carries at
most `s` bits outside the registered inputs (`Computation.carries`). -/
def CarriedAtMost (s : ℕ) : Set (Computation L E) := {M | M.carries F i j M.registeredᶜ ≤ s}

/-- **Bandwidth's clause of `𝒜`** at window `(i, j)`: during the window the links deliver to its server at least
`x_b` bits of the declared circuit's gates, a bit counted at each tick it is read (`Computation.delivered`). -/
def DeliveredAtLeast (x_b : ℕ) : Set (Computation L E) := {M | x_b ≤ M.delivered F i j M.declared}

/-- **The count's clause of `𝒜`** at window `(i, j)`: during the window the links deliver to its server at most
`y_b` bits in all (the network attester's count; every feasible computation is delivered at most what the server's
links carry). -/
def DeliveredAtMost (y_b : ℕ) : Set (Computation L E) := {M | M.delivered F i j univ ≤ y_b}

/-- **Work's clause of `𝒜`** at window `(i, j)`: the declared circuit's gates do at least `x_w` work in the
window. -/
def WorkAtLeast (x_w : ℕ) : Set (Computation L E) :=
  {M | x_w ≤ M.run.A.work M.usage.π (M.window F i j ∩ M.declared)}

end Clauses

/-- **`𝒜`, the computations consistent with what the audits account for**, at the amounts `x_s`, `x_b`, `x_w` and
`y_b`: at each window the memory and bandwidth audits cover, memory's clause, bandwidth's and the count's
(`HeldAtLeast`, `DeliveredAtLeast`, `DeliveredAtMost`), and at each window they miss, work's (`WorkAtLeast`). Each
clause is what one audit's guarantee concludes of an accepted run's computation, and none reads a hardware model. -/
def A [DecidableEq L] (F : Frame L) (x_s x_b x_w y_b : ℕ) : Set (Computation L E) :=
  {M | ∀ i j,
    (finProdFinEquiv (i, j) ∉ F.missed →
      M ∈ HeldAtLeast F i j x_s ∧ M ∈ DeliveredAtLeast F i j x_b ∧ M ∈ DeliveredAtMost F i j y_b) ∧
    (finProdFinEquiv (i, j) ∈ F.missed → M ∈ WorkAtLeast F i j x_w)}

end Slowdown.Security
