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
hardware, and `Frame.m`, `Frame.b` and `Frame.Φ` are the hardware's limits on the frame's servers, which the bound
on training reads.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.Security

open Verity ResourceAccounting Finset

namespace Frame

variable {L E : Type*} (F : Frame L) (hw : Hardware L E)

/-- **The frame is on the hardware** `hw`: each of its servers is a location of `hw`, one its limits are stated at. -/
def On : Prop := ∀ i, F.server i ∈ hw.units

/-- `m`: the most bits a server carries across a tick, on the hardware `hw`. -/
def m : ℕ := univ.sup fun i => hw.M (F.server i)

/-- `b`: the most bits a server's links carry a tick, on the hardware `hw`. -/
noncomputable def b [Fintype E] : ℕ := univ.sup fun i => linkCapacity hw.ends hw.β (F.server i)

/-- `Φ`: the most work a server does a tick, on the hardware `hw`. -/
def Φ : ℕ := univ.sup fun i => hw.compute (F.server i)

end Frame

variable {L E : Type*}

/-- **Latency's clause of `𝓗`**: a gate reads only gates placed no later than the latency between their leaves
allows (`Placed.Causal`). `Guarantees.Secure` reads of it only that a gate reads no gate placed after it; the latency
is what a timed audit's deadline rests on. -/
def Causal (hw : Hardware L E) : Set (Computation L E) := {M | M.run.A.Causal hw.ℓ}

/-- **Compute's clause of `𝓗`**: the gates at a location over an interval of ticks use at most the location's
compute a tick (`Placed.ComputeRate`). -/
def WorkWithin (hw : Hardware L E) : Set (Computation L E) :=
  {M | M.run.A.ComputeRate hw.units M.usage.π hw.compute}

/-- **Memory's clause of `𝓗`**: each location's state, what its leaves hold and what is in flight between them, is
within the location's memory at every tick (`Actual.Run.Memory`). -/
def HeldWithin (hw : Hardware L E) : Set (Computation L E) := {M | M.run.Memory hw.units hw.M}

/-- **The links' clause of `𝓗`**: each link delivers at most its capacity a tick (`Placed.Links`). -/
def DeliveredWithin (hw : Hardware L E) : Set (Computation L E) :=
  {M | M.run.A.Links hw.ends hw.β M.usage.link}

/-- **`𝓗`, the feasible computations** on the hardware `hw`: its four clauses together. It reads the hardware's
locations, their latencies, compute and memory, and its links with their capacities, and nothing of the audits'
frame. -/
def H (hw : Hardware L E) : Set (Computation L E) :=
  {M | M ∈ Causal hw ∧ M ∈ WorkWithin hw ∧ M ∈ HeldWithin hw ∧ M ∈ DeliveredWithin hw}

end Slowdown.Security
