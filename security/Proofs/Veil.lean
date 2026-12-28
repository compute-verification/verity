import Proofs.Veil.Code
import Proofs.Veil.Inner
import Proofs.Veil.Sound
import Proofs.Veil.Hiding

/-!
# VEIL

VEIL makes one repetition of an argument zero knowledge: each algebraic message `v` is sent as `v + h` under a pad `h`
the prover committed to first, and an inner argument shows that the affine forms this leaves in the pads vanish.
`Veil/Sound.lean`: `veil_sound`. `Veil/Hiding.lean`: `MaskedRun.shvzk`. `Proofs/Flock/Veil.lean` applies it to Flock.
-/
