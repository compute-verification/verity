module

public import Proofs.Veil.Sound
public import Proofs.Flock.Soundness.Discharge.ZkSession.Algebraic
public import Proofs.Flock.Soundness.SoundnessPad

/-!
# VEIL applied to Flock

VEIL's affine forms and product-pad indices are Flock's (`ZkSession.Lin`, `ZkSession.Triple`), so Flock's masked
repetition (`ZkSession.repMaskedZK`) is a VEIL masked phase as it stands, coupled to the clear repetition by
`ZkSession.repMaskedZK_couple`. This module is the only place the standalone VEIL meets Flock's protocol.

* `veil_eq_repZK`: VEIL over a masked phase, with the pads code `C`, is by definition Flock's deployed `--zk` repetition
  (`ZkSession.repZK`) at `C`'s fields.
* `rep_sound`: one masked Flock repetition from a doomed start accepts with probability at most
  `padRepError + C.error δ`. The deployed table states the same bound with the code's fields as separate parameters
  (`ZkSession.rep_sound_pad_zk`).

## Scope

One masked repetition is `veil (C.inner tr) (repMaskedZK …)`: the prover sends the pads words `Ch, Cμ` (whole: the oracle
idealization of their commitment); then Flock's masked rep runs (zerocheck, lincheck and opening on the pads `PA`, the
padded level 0 on `P`, `final_c'`), every algebraic message `v + h`, ending with the clear verdict and seven rows affine in
the pads; then the inner proof on those seven rows and the sacrifice's three. Its verdict is the clear verdict and the
inner proof's.

The coupling: for every pad vector `h` with `h_ab = h_fa·h_fb`, unmasking each message at `h` turns a masked prover into
a clear one, so the masked rep ends accepting with every row vanishing at `h` no more often than the clear rep
(`repPad`) accepts. The bound's two terms enter at two places:

* `C.error δ = (N + 3)/|F| + (1 − δ)^q`, in `veil_sound` through `PadCode.inner_sound`, where the inner proof fails to
  name one pad vector `h` (the unique decoding of `Ch`) at which the rows vanish and the product holds: BCIKS20's
  `N/|F|` when `Ch, Cμ` are far, the sacrifice's, the batch's and `β`'s `1/|F|` each when they are close, and
  `(1 − δ)^q` for the queries.
* `padRepError = piopError + padMidLevelError + ligeritoError` (zerocheck, lincheck and opening; padded level 0 to
  level 1; the later levels), in `rep_sound_pad`, the clear rep's bound from a doomed start, applied through the coupling
  at the decoded `h`.

This is soundness of one repetition against an unbounded prover. It is not knowledge soundness (no extractor), not the
hash commitment to the pads words, and not the table of two repetitions with its link points (`padTableError`).
-/

@[expose] public section

namespace Veil.Flock

open Verity Verity.Game FlockSoundness FlockSoundness.Game FlockSoundness.Discharge.ZkSession Model Accounting
open scoped ENNReal NNReal

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]

/-- **The game VEIL analyzes is Flock's deployed `--zk` repetition**, by definition: the same messages, coins and
verdict at every node. -/
theorem veil_eq_repZK {s n : ℕ} (C : PadCode F s) (tr : Triple s) (phase : MaskedPhase F s n) :
    veil (C.inner tr) phase = repZK C.dom s C.nP C.q C.pos tr phase := rfl

/-- **One masked Flock repetition is sound**: from a doomed start, at most the clear rep's error plus the inner proof's.
-/
theorem rep_sound (A : Arith F K) (hA : A.Correct) (S : Statement) (sch : Schedule)
    (hshape : 2 ≤ sch.levels.length ∧ (sch.levels.headD default).lanes = sch.k0 ∧
      sch.m - 7 = sch.k0 + (sch.levels.headD default).logCols ∧
        levelsChained sch.levels sch.ext = true)
    (hmsch : sch.m = S.m) (hm : 13 ≤ S.m) (t : ℕ) (hpad : PadOK sch.level₀ t) (c₀ : F)
    (e r mPts : ℕ) (C₀ : Oracle F) (extra : List (Claim F S.m))
    (hextra : extra.length = 2 * S.regions.length)
    (hdoom : RepDoomedW A S sch (padWits A sch t c₀ C₀) extra)
    {np : ℕ} (P : Pads0 np e) (PA : PadsA np) (tr : Triple np) (C : PadCode F np) [NeZero (np + C.nP)] (δ : ℝ≥0)
    (hC : C.Valid δ) :
    value (· = true) (veil (C.inner tr) (repMaskedZK A P PA tr S sch hm t c₀ r C₀ extra)) ≤
      ENNReal.ofReal (padRepError sch (S.shape mPts) t e) + C.error δ :=
  have := hA.charTwo
  veil_sound _ tr _ _ (C.inner_sound δ hC tr) _ _ fun h htr =>
    (repMaskedZK_couple A hA P PA tr S sch hm t c₀ r C₀ extra h htr).trans
      (rep_sound_pad A hA S sch hshape hmsch hm t hpad c₀ e r mPts C₀ extra hextra hdoom)

end Veil.Flock
