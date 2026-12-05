module

public import Proofs.Slowdown
public import Proofs.Core
public import Proofs.InferenceOnly.Rate
public import Proofs.InferenceOnly.PartitionCovers
public import Proofs.InferenceOnly.CompliesCK

/-!
# Proofs of the inference-only policy's guarantees

A `(c, k)`-partition's completed proof blocks cover the circuit (`PartitionCovers`), the policy as a `(c, k)`-partition
(`CompliesCK`), and an exact tiling's rate (`Rate`).
-/
