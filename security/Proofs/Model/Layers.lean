module

public import Proofs.Model.Argument
public import Proofs.Core.Scheme
public import Proofs.Core.Game.Union
public import Proofs.Core.Game.Flip
public import Proofs.Core.Game.InterleaveBridge

/-!
# The sampling and accounting layers are guarantees of the one form

Core states what the audit gives a scheme (`AuditBound`) and what a scheme gets back (`Scheme.GetsBack`) under any
probability on runs. Under a run's value against every developer each is `Sound`: the audit's bound is the claim
`Guarantees.Sampled` concludes, and what a scheme gets back is its amount, enforced where the verifier accepts and
the log meets the scheme's conditions. `accounted` is the accounting layer (`Scheme.accountingLayer`) between them.
`OwnCoins` is the period's rule: a bound over one coordinate of the coins at every value of the others is a bound
over them all, since resampling one coordinate leaves the average unchanged (`avg_update_pi`).
-/

@[expose] public section

namespace Verity.SecurityProofs

open scoped ENNReal

theorem auditBound_iff_sound {U α : Type} (g : Game α) (L : α → SamplingDesign U) (accepts : α → Prop)
    (incorrect : α → Finset U) (ε : ℝ≥0∞) :
    AuditBound L (fun p => Game.value p g) accepts incorrect ε ↔
      ∀ δ, Sound g accepts (fun a => δ < (L a).missProb (incorrect a)) (δ + ε) := by
  simp only [AuditBound, Sound, not_lt]

theorem getsBack_iff_sound (S : Scheme) (g : Game S.Run) (L : S.Run → SamplingDesign S.Block) (δ ε : ℝ≥0∞) :
    S.GetsBack L (fun p => Game.value p g) δ ε ↔
      Sound g (fun r => S.accepts r ∧ S.logOK r)
        (fun r => S.over r ≤ S.under r + S.missable (L r) δ + S.charges) (δ + ε + S.δscheme) := by
  simp only [Scheme.GetsBack, Sound, not_le, and_assoc]

/-- **From a sample to an amount.** Where a run is sound, at every cutoff, for "the scheme's incorrect blocks are a
set the sample misses with probability more than `δ`", and breaks the scheme's own assumptions with probability at
most `δscheme`, it is sound for the scheme's amount: `over` is at most `under` plus the missable cost and the
charges. -/
theorem accounted (S : Scheme) (g : Game S.Run) (L : S.Run → SamplingDesign S.Block) (ε : ℝ≥0∞)
    (h : ∀ δ, Sound g S.accepts (fun r => δ < (L r).missProb (S.incorrect r)) (δ + ε))
    (hbreaks : Game.value S.breaks g ≤ S.δscheme) (δ : ℝ≥0∞) :
    Sound g (fun r => S.accepts r ∧ S.logOK r)
      (fun r => S.over r ≤ S.under r + S.missable (L r) δ + S.charges) (δ + ε + S.δscheme) :=
  (getsBack_iff_sound S g L δ ε).1 (Scheme.accountingLayer S L (fun p => Game.value p g) ε
    (fun _ _ hpq => Game.value_mono hpq g) (fun p q => Game.value_or_le p q g)
    ((auditBound_iff_sound g L S.accepts S.incorrect ε).2 h) hbreaks δ)

theorem OwnCoins : Guarantees.OwnCoins := by
  intro T Ω _ _ C world p t h
  refine (enforces_coins_iff world p).2 (sound_flip_iff.2 ?_)
  unfold Game.prCoin
  rw [← Game.avg_update_pi t]
  exact (Game.avg_mono fun ξ => sound_flip_iff.1 ((enforces_coins_iff _ _).1 (h ξ))).trans_eq (Game.avg_const _)

end Verity.SecurityProofs
