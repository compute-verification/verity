module

public import Definitions.Model.Computation
public import Definitions.InferenceOnly

/-!
# The policy: the declared circuit is inference-only (trusted)

The inference-only policy is a predicate on a registered circuit (`InferenceOnly.Policy`: `Complies c k`,
`CompliesAtMost c k n`, `CompliesRate c α`). Its clause on a computation is that the declared circuit's gates, as a
circuit whose inputs are what they read with the registered inputs its baseline (`Computation.declaredCircuit`),
comply (`Complying`).

No statement of the model reads the clause. `Slowdown.Guarantees.Secure` bounds training from the hardware's limits
and the amounts, whatever the declared circuit is, and takes what a reference training algorithm shares with the
declared circuit as a parameter of `ℬ` (`Shared`). The policy is what bounds that: a circuit of inference blocks
holds little of a reference training algorithm (`Slowdown.Guarantees.ThreadedReadsSlots` and
`Slowdown.Cut.Guarantees.CountHE`, each stated of a registered circuit). No statement takes `Complying` to a value of
`Shared`.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.Security

open Verity ResourceAccounting

variable {L E : Type*}

/-- **The declared circuit** of a computation: its declared gates as a circuit whose inputs are what they read
(`Placed.cut`), with the registered inputs its baseline. -/
noncomputable def Computation.declaredCircuit (M : Computation L E) : RegisteredCircuit :=
  .ofCircuit (M.run.A.cut M.declared) M.registered fun a ha => by simp [Placed.cut, M.registered_input a ha]

/-- **The policy's clause**: the computations whose declared circuit complies with `policy`. -/
def Complying (policy : Policy) : Set (Computation L E) := {M | policy M.declaredCircuit}

end Slowdown.Security
