import constructions.FlockTyped.Lincheck
import constructions.FlockTyped.Zerocheck
import constructions.FlockTyped.Sumcheck
import constructions.FlockTyped.Loop
import constructions.FlockTyped.Masked

/-! # Flock's two sumchecks as ordinary functions

`lincheck r c z` is the honest computation on the circuit and witness tables at the coins r: the folded claim and
witness, and the response it sends. `check` is the verifier's function of a response. The arithmetic is an argument,
so the laws read them at a field and the verifier at `F128`. Who speaks when is not stated here. The laws and ties are
under `security/Proofs/Constructions/FlockTyped/`. -/
