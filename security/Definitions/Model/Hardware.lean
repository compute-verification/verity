module

public import Definitions.Model.Computation

/-!
# The feasible computations on a hardware (trusted)

`H hw` is the computations the hardware `hw` can run, four clauses of the hardware alone, each a set: the latency
between a wire's two gates (`Causal`), the compute rate (`WorkWithin`), memory on what the run holds (`HeldWithin`)
and the links (`DeliveredWithin`). A hardware assumption is a clause, and a statement names the clauses it reads:
each limit is paired with the amount a subprotocol accounts for of it, work with the compute rate, bits held with
memory and bits delivered with the links, and a deployment that accounts for work alone assumes the compute rate
alone. `H` reads nothing of the frame or the amounts. `Frame.On` says a frame's servers are locations of the
hardware, and `Frame.b` is the most a server's links carry a tick.
-/

@[expose] public section

open InferenceOnly

namespace Verity.Security

open Verity ResourceAccounting Finset

namespace Frame

variable {L E : Type*} (F : Frame L) (hw : Hardware L E)

/-- **The frame is on the hardware** `hw`: each of its servers is a location of `hw`, one its limits are stated at. -/
def On : Prop := ∀ i, F.server i ∈ hw.units

/-- `b`: the most bits a server's links carry a tick, on the hardware `hw`. -/
noncomputable def b [Fintype E] : ℕ := univ.sup fun i => linkCapacity hw.ends hw.β (F.server i)

end Frame

variable {L E : Type*}

/-- **Latency's clause of `𝓗`**: a gate reads only gates placed no later than the latency between their leaves
allows (`Placed.Causal`). `ReadsAccounted` reads of it only that a gate reads no gate placed after it; the latency
is what a timed audit's deadline rests on. -/
def Causal (hw : Hardware L E) : Set (Computation L E) := {M | M.run.A.Causal hw.ℓ}

/-- **Compute's clause of `𝓗`**: the gates at a location over an interval of ticks use at most the location's
compute a tick (`Placed.ComputeRate`). -/
def WorkWithin (hw : Hardware L E) : Set (Computation L E) :=
  {M | M.run.A.ComputeRate hw.units M.usage.π hw.compute}

/-- **Memory's clause of `𝓗`**: each location's state, what its leaves hold and what is in flight between them, is
within the location's memory at every tick (`Actual.Run.Memory`). -/
def HeldWithin (hw : Hardware L E) : Set (Computation L E) := {M | M.run.Memory hw.units hw.M}

/-- **The links' clause of `𝓗`**: every wire between two leaves runs on a link joining them, and each way each link
delivers at most its capacity a tick, counted at the readers' ticks. It is `Placed.Links` without the clause that
such a wire's source is computed: a gate reads an input placed at another leaf, a registered one among them, over a
link as it reads a computed gate. -/
def DeliveredWithin (hw : Hardware L E) : Set (Computation L E) :=
  {M | (∀ g, ∀ a ∈ M.run.A.reads g, M.run.A.x a ≠ M.run.A.x g →
      hw.ends (M.usage.link g a) = (M.run.A.x a, M.run.A.x g) ∨
        hw.ends (M.usage.link g a) = (M.run.A.x g, M.run.A.x a)) ∧
    ∀ e y a b, M.run.A.width (M.run.A.readOn M.usage.link e y (Set.Ico a b)) ≤ hw.β e * (b - a)}

/-- **`𝓗`, the feasible computations** on the hardware `hw`: its four clauses together. It reads the hardware's
locations, their latencies, compute and memory, and its links with their capacities, and nothing of the audits'
frame. -/
def H (hw : Hardware L E) : Set (Computation L E) :=
  {M | M ∈ Causal hw ∧ M ∈ WorkWithin hw ∧ M ∈ HeldWithin hw ∧ M ∈ DeliveredWithin hw}

end Verity.Security
