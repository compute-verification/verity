module

public import Definitions.Model.Circuits
public import Definitions.Model.Argument

/-!
# The policy: the declared circuit is inference-only (trusted)

The verifier checks the inference-only policy on the circuit `d` the developer declares: `d`'s inference blocks,
the registered compiler's (`RegisteredCircuit.𝓘`), are at most `n` and a `(c, k)`-partition (`Partition.IsCK`). The
check reads `d` alone and has no error.

What ties `d` to the computation is a set the proof layer enforces (`Definitions.System.Proof`), `DeclaredBut F d
B`: the computation's declared gates are gates of `d`, computed as `d` has them but for at most `B` of `d`'s proof
blocks (`DeclaredOutside` at some `B` of them). A sampled proof of the proof blocks gives no more than that at any
`B`, and `B = 0` is a proof of every block.

What the model reads of the two is `Inference` (`PolicyInference`): an inference block of `d` that holds none of
the `B` proof blocks is a block of the developer's circuit, and the declared gates of the others, at most `c` a
block, are the gates left out.
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting Finset

variable {L E : Type*} [DecidableEq L] (F : Frame L)

/-- **The declared gates are the circuit `d`, computed as `d` has them outside the proof blocks `S`.** Each gate of
`d` is a gate of the developer's circuit (`gate`), a registered input of `d` a registered input, and every declared
computed gate is a computed gate of `d`. Outside `S`, the computed gates of `d` are declared computed gates, no two
the same, each reading only what `d` has it read. Of a gate of a proof block in `S` it says only that the gate is
`d`'s. -/
def DeclaredOutside (d : RegisteredCircuit) (S : Finset (Fin d.m)) : Set (Computation L E) :=
  {M | ∃ gate : Fin d.D.N → Fin (M.circuit F).D.N,
    (∀ g ∈ d.θ, gate g ∈ (M.circuit F).θ) ∧
    (M.circuit F).D.computed ∩ M.declared ⊆ d.D.computed.image gate ∧
    (∀ g h u v, d.P.unit g = some u → d.P.unit h = some v → u ∉ S → v ∉ S → gate g = gate h → g = h) ∧
    ∀ g u, d.P.unit g = some u → u ∉ S →
      gate g ∈ (M.circuit F).D.computed ∩ M.declared ∧ (M.circuit F).D.reads (gate g) ⊆ (d.D.reads g).image gate}

/-- **The declared gates are the circuit `d`, computed as `d` has them but for `B` proof blocks**: outside some
set of at most `B` of them (`DeclaredOutside`). -/
def DeclaredBut (d : RegisteredCircuit) (B : ℕ) : Set (Computation L E) :=
  {M | ∃ S : Finset (Fin d.m), S.card ≤ B ∧ M ∈ DeclaredOutside F d S}

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity Slowdown.Security

/-- **A declared circuit that passes the check, computed but for `B` proof blocks, is inference blocks of the
developer's circuit but for `B c` gates.** Where `d`'s inference blocks are at most `n` and a `(c, k)`-partition, a
computation in `DeclaredBut F d B` is in `Inference F c k n (B * c)`: an inference block of `d` that holds none of
the `B` proof blocks reads in the developer's circuit only what it reads in `d`, and the others, at most `B` since a
proof block lies inside one inference block, have at most `c` gates each. -/
def PolicyInference : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (c k n B : ℕ) (d : RegisteredCircuit) (M : Computation L E),
    d.n ≤ n → d.𝓘.IsCK d c k → M ∈ DeclaredBut F d B → M ∈ Inference F c k n (B * c)

end Slowdown.Guarantees
