import constructions.FlockTyped.Lincheck
import constructions.FlockTyped.Zerocheck
import constructions.FlockTyped.Sumcheck
import constructions.FlockTyped.Loop
import constructions.FlockTyped.Masked

/-! # Flock's two sumchecks

`lincheck r c z` and `zerocheck` are the honest computations: a useful value and the response they send. `check`,
`update`, `zerocheckRound` and `zerocheckCheck` are the verifier's. `Sumcheck.lean` is the loop as one graph of
Core's (`round`, `sumcheck`), with the lincheck's and the zerocheck's instances; `Masked.lean` runs the same loop behind
pads. `Loop.lean` is the loop's run against any prover: timing (`sumcheck_fixed`), the empty run, the honest run and
the refusal of a malformed reply. The laws that need a field are under `security/Proofs/Constructions/FlockTyped/`. -/
