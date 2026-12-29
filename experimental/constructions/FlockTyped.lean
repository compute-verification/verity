import constructions.FlockTyped.Lincheck
import constructions.FlockTyped.Zerocheck

/-! # Flock's two sumchecks as functions of typed values

`lincheck` and `zerocheck` take a phase's messages and coins and return the claims it leaves. The arithmetic is an
argument, so the soundness theorems read these functions at an abstract field, and the verifier at `F128`, in the clear
or masked. Who speaks when is not stated here. The theorems are under `security/Proofs/Constructions/FlockTyped/`. -/
