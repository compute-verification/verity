module

public import Definitions.Flock.Game
public import Proofs.Veil.Sound

/-!
# The `--zk` inner proof and rep, in Flock's parameters

Flock's `--zk` rep is VEIL (`Proofs.Veil.Sound`) over the pads code, and its inner proof is VEIL's
(`Proofs.Veil.Inner`). This module defines nothing of its own: it keeps VEIL's names in `ZkSession`, and reads the two
games with the pads code's fields `dom, nP, q, pos` as separate parameters, as Flock's tables carry them.
-/

@[expose] public section

namespace FlockSoundness.Discharge.ZkSession

open Game Veil

export Veil (Lin Lin.mk Lin.coef Lin.const Lin.eval Triple Triple.mk Triple.fa Triple.fb Triple.ab Triple.tx Triple.ty
  Triple.tw tripleRows tripleRows_eval_zero tripleRows_eval_one tripleRows_eval_two batchCoef batchT batch_eval enc head
  innerCheck εInner)

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/-- VEIL's inner proof (`Veil.innerGame`) over the pads code with fields `dom, nP, q, pos`. -/
abbrev innerGame {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N) {nA : ℕ} (rows : Fin nA → Lin F s)
    (tr : Triple s) (Ch Cμ : Fin N → F) : Game Bool :=
  Veil.innerGame ⟨N, dom, nP, q, pos⟩ rows tr Ch Cμ

/-- **A `--zk` rep**: VEIL (`Veil.veil`) over the pads code with fields `dom, nP, q, pos`: the pads commitment, the
masked phase, and the inner proof on the phase's rows. -/
abbrev repZK {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N) {nA : ℕ} (tr : Triple s)
    (phase : MaskedPhase F s nA) : Game Bool :=
  veil ((⟨N, dom, nP, q, pos⟩ : PadCode F s).inner tr) phase

end FlockSoundness.Discharge.ZkSession
