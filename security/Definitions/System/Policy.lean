module

public import Definitions.Model.Bad
public import Definitions.Model.Circuits
public import Definitions.Model.Argument
public import Definitions.InferenceOnly

/-!
# The policy: the declared circuit is inference-only (trusted)

The inference-only policy is a predicate on a declared circuit (`InferenceOnly.Policy`: `Complies c k`,
`CompliesAtMost c k n`, `CompliesRate c α`), which the verifier checks on the circuit the developer declares. It is
a subprotocol with no error (`policyCheck`): it enforces the computations whose declared circuit, the declared gates
as a circuit whose inputs are what they read with the registered inputs its baseline
(`Computation.declaredCircuit`), complies (`Complying`). It enforces that where the circuit the developer declares
is the computation's declared circuit (`PolicyComplies`).

What the model reads of the policy is `SharesAtMost`: every reference training algorithm that trains inside the
computation shares at most `sh` with the declared circuit. A circuit of inference blocks holds little of a reference
training algorithm (`Slowdown.Guarantees.ThreadedReadsSlots` and `Slowdown.Cut.Guarantees.CountHE`, each stated of a
declared circuit), but no statement takes `Complying policy` into `SharesAtMost F tb sh` at a value of `sh`: a
deployment's statement (`SystemSecure`) asks it of the sets it composes.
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

/-- **The policy's set**: the computations whose declared circuit complies with `policy`. -/
def Complying (policy : Policy) : Set (Computation L E) := {M | policy M.declaredCircuit}

/-- **The policy as a subprotocol**: at the output `a` the verifier checks `policy` on the circuit `declared a` the
developer declares. It enforces `Complying policy`, and it has no error. -/
def policyCheck {α : Type} (policy : Policy) (declared : α → RegisteredCircuit) : Narrowing α (Computation L E) :=
  ⟨fun a => policy (declared a), fun _ => Complying policy, 0⟩

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity Slowdown.Security

universe v

/-- **The policy enforces that the declared circuit complies**, where for every program and at every output the
circuit the developer declares is the computation's declared circuit. That premise is the tie from what the
developer declares to what the machines did, and no statement here gives it. -/
def PolicyComplies : Prop :=
  ∀ {L E : Type*} {α : Type} (I : Interaction.{_, v} α (Computation L E)) (policy : Policy)
    (declared : α → RegisteredCircuit), (∀ P a, (I.circuit P a).declaredCircuit = declared a) →
    (policyCheck policy declared).Enforces I

/-- **A complying declared circuit is inference blocks of the developer's circuit.** A computation whose declared
circuit has at most `n` `(c, k)`-inference blocks, and whose declared gates ran on the frame's servers before its
last tick (`DeclaredWithin`), is in `Inference F c k n`: a block reads the same gates in the developer's circuit as
in the declared one. -/
def PolicyInference : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (c k n : ℕ) (M : Computation L E),
    M ∈ Complying (CompliesAtMost c k n) → M ∈ DeclaredWithin F → M ∈ Inference F c k n

end Slowdown.Guarantees
