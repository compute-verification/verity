import Proofs.Veil.Code
import Proofs.Veil.Inner
import Proofs.Veil.Sound
import Proofs.Veil.Hiding

/-!
# VEIL: the reader's map

VEIL makes one repetition of an argument zero knowledge: every algebraic message `v` is sent as `v + h` under a
pad `h` the prover committed to first, and an inner argument shows that the affine forms the masked phase leaves
in the pads all vanish. Nothing here is about Flock's protocol; `Proofs/Flock/Veil.lean` is where the two meet.

* `Veil/Code.lean`: the pads code, a Reed–Solomon code on ArkLib's, with unique decoding and BCIKS20's correlated
  agreement as a coin bound.
* `Veil/Inner.lean`: the inner proof and its soundness, `inner_sound`, with error `(N + 3)/|F| + (1 − δ)^q`.
* `Veil/Sound.lean`: `veil inner phase` and what it preserves: `veil_sound`, soundness of one repetition at the
  clear protocol's error plus the inner argument's, from a `MaskedPhase` coupled to the clear protocol.
* `Veil/Hiding.lean`: what it establishes: `veil_real_eq`, the real view is the simulator's kernel on the real
  masked messages, and `MaskedRun.shvzk`, `inner_SHVZK`, special honest-verifier zero knowledge in the generic
  definition. Efficiency of the simulator is not modelled, and general zero knowledge is not stated.

One import reaches a Flock module: `Veil/Code.lean` takes `enc`, `head` and `Agree` from Flock's
`ZkSession/Inner.lean`, whose digests the lock records, until those three definitions move.
-/
