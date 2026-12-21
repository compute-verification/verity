module

public import Proofs.Veil
public import Proofs.Flock.Soundness.Discharge.ZkSession.Algebraic
public import Proofs.Flock.Soundness.SoundnessPad

/-!
# VEIL applied to Flock

Flock supplies its masked rep (`mask`) and proves that it is coupled to the clear rep at the
clear rep's soundness error (`mask_coupled`). One masked repetition is then sound
(`rep_sound`) by `veil_sound`, with no other appeal to Flock's algebra.
-/

@[expose] public section

namespace Veil.Flock

open Verity Verity.Game FlockSoundness FlockSoundness.Game FlockSoundness.Discharge.ZkSession Model Accounting
open scoped ENNReal NNReal

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]

/-- Flock's masked rep: each algebraic message masked by its own pad (`P`, `PA`), with
the product pads named by `tr`. Its seven rows are the clear checks the verifier can no longer make. -/
noncomputable abbrev mask (A : Arith F K) {np e : ℕ} (P : Pads0 np e) (PA : PadsA np) (tr : Triple np)
    (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (t : ℕ) (c₀ : F) (r : ℕ) (C₀ : Oracle F)
    (extra : List (Claim F S.m)) : MaskedPhase F np 7 :=
  repMaskedZK A P PA tr S sch hm t c₀ r C₀ extra

/-- **Flock's correspondence.** The masked rep is coupled to the clear rep at the clear
rep's acceptance probability. -/
theorem mask_coupled (A : Arith F K) (hA : A.Correct) {np e : ℕ} (P : Pads0 np e) (PA : PadsA np)
    (tr : Triple np) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m) (t : ℕ) (c₀ : F) (r : ℕ)
    (C₀ : Oracle F) (extra : List (Claim F S.m)) :
    Coupled (mask A P PA tr S sch hm t c₀ r C₀ extra) tr
      (value (· = true) (repPad A S sch hm t c₀ e r C₀ extra)) :=
  fun h htr => repMaskedZK_couple A hA P PA tr S sch hm t c₀ r C₀ extra h htr

/-- **One masked Flock repetition is sound**: from a doomed start, at most the clear rep's
error plus the inner proof's. -/
theorem rep_sound (A : Arith F K) (hA : A.Correct) (S : Statement) (sch : Schedule)
    (hshape : 2 ≤ sch.levels.length ∧ (sch.levels.headD default).lanes = sch.k0 ∧
      sch.m - 7 = sch.k0 + (sch.levels.headD default).logCols ∧
        levelsChained sch.levels sch.ext = true)
    (hmsch : sch.m = S.m) (hm : 13 ≤ S.m) (t : ℕ) (hpad : PadOK sch.level₀ t) (c₀ : F)
    (e r mPts : ℕ) (C₀ : Oracle F) (extra : List (Claim F S.m))
    (hextra : extra.length = 2 * S.regions.length)
    (hdoom : RepDoomedW A S sch (padWits A sch t c₀ C₀) extra)
    {np : ℕ} (P : Pads0 np e) (PA : PadsA np) (tr : Triple np) (C : PadCode F np) [NeZero (np + C.nP)]
    (δ : ℝ≥0) (hC : C.Valid δ) :
    value (· = true) (veil C tr (mask A P PA tr S sch hm t c₀ r C₀ extra)) ≤
      ENNReal.ofReal (padRepError sch (S.shape mPts) t e) + C.error δ :=
  have := hA.charTwo
  veil_sound C δ hC tr _ _ fun h htr => (mask_coupled A hA P PA tr S sch hm t c₀ r C₀ extra h htr).trans
    (rep_sound_pad A hA S sch hshape hmsch hm t hpad c₀ e r mPts C₀ extra hextra hdoom)

end Veil.Flock
