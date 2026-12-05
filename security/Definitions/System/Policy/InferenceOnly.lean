module

public import Definitions.Model.Circuits
public import Definitions.Model.Argument

/-!
# The policy: the declared circuit is inference-only (trusted)

The policy's verdict on the circuit `d` the developer declares is that `d`'s computed gates divide into at most `n`
blocks of a `(c, k)`-partition (`InferenceOnly.CompliesAtMost`, `Partition.IsCK`). The argument reads it at blocks
each proof block of `d` lies inside (`CompliesNested`), as the registered compiler's inference blocks
(`RegisteredCircuit.𝓘`) are. The check reads `d` alone and has no error.

What ties `d` to the computation is a set the proof layer enforces (`Definitions.System.Proof.Spot`), `DeclaredBut F d
B`: the computation's declared gates are gates of `d`, computed as `d` has them but for at most `B` of `d`'s proof
blocks (`DeclaredOutside` at some `B` of them). A sampled proof of the proof blocks gives no more than that at any
`B`, and `B = 0` is a proof of every block.

What the model reads of the two is `Inference` (`PolicyInference`): a block of the partition that holds none of the
`B` proof blocks is a block of the developer's circuit, and the declared gates of the others, at most `B` blocks
since a proof block lies inside one and at most `c` gates a block, are the gates left out. So the policy is a layer
on the proof layer (`policy`), sound on it with no error (`PolicySound`).
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting Finset

/-- **The policy's verdict at blocks the proof blocks lie inside**: `d`'s computed gates divide into at most `n`
blocks of a `(c, k)`-partition, each proof block of `d` inside one of them. It is the policy's own verdict
(`InferenceOnly.CompliesAtMost`) with the nesting, which the registered compiler's inference blocks have. -/
def CompliesNested (c k n : ℕ) (d : RegisteredCircuit) : Prop :=
  ∃ B ≤ n, ∃ Q : Partition d.D B, Nonempty (d.P.Refines Q) ∧ Q.IsCK d c k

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

/-- **The policy**, a layer with no rounds, on the layer that ties the declared circuit to the computation. It
accepts where the circuit `declared a` the output holds passes the check, and its set is the computations whose
declared gates are inference blocks but for `B c` of them. -/
def policy (c k n B : ℕ) {α : Type} (declared : α → RegisteredCircuit) : Layer α (Computation L E) :=
  ⟨fun a => CompliesNested c k n (declared a), fun _ => Inference F c k n (B * c), 0⟩

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity Slowdown.Security

universe v

/-- **A declared circuit that passes the check, computed but for `B` proof blocks, is inference blocks of the
developer's circuit but for `B c` gates.** Where `d`'s computed gates divide into at most `n` blocks of a
`(c, k)`-partition that its proof blocks lie inside (`CompliesNested`), a computation in `DeclaredBut F d B` is in
`Inference F c k n (B * c)`: a block that holds none of the `B` proof blocks reads in the developer's circuit only
what it reads in `d`, and the others, at most `B` since a proof block lies inside one block, have at most `c` gates
each. -/
def PolicyInference : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (c k n B : ℕ) (d : RegisteredCircuit) (M : Computation L E),
    CompliesNested c k n d → M ∈ DeclaredBut F d B → M ∈ Inference F c k n (B * c)

/-- **The policy is sound on the proof layer, with no error.** Where at every output the set of the layer `proofs`
is within `DeclaredBut F (declared a) B`, the declared gates the declared circuit's but for `B` proof blocks, the
policy is a sound layer on it: its check reads the declared circuit alone, and `PolicyInference` gives its set. -/
def PolicySound : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (c k n B : ℕ) (declared : α → RegisteredCircuit) (proofs : Layer α (Computation L E)),
    (∀ a, proofs.enforced a ⊆ DeclaredBut F (declared a) B) → (policy F c k n B declared).SoundOver I [proofs]

end Slowdown.Guarantees
