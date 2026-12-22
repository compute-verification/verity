module

public import Proofs.Veil.Sound
public import Proofs.Flock.Soundness.Discharge.ZkSession.Algebraic
public import Proofs.Flock.Soundness.SoundnessPad
import Proofs.Core.Game.Interleave

/-!
# VEIL applied to Flock, against the standalone VEIL

Flock's masked repetition (`repMaskedZK`) ends with rows in Flock's own affine forms (`ZkSession.Lin`) and names its
product pads in Flock's `ZkSession.Triple`. `rows` and `triple` read them as VEIL's (`Veil.Lin`, `Veil.Triple`): the same
coefficients and constant, the same six indices, so `Lin.eval` and `Admissible` agree by definition (`eval_lin`). This
module is the only place the standalone VEIL meets Flock; `Proofs.Veil.Sound` imports nothing of Flock.

* `mask`: Flock's masked repetition as a VEIL masked phase.
* `mask_coupled`: it is coupled to the clear repetition at the clear repetition's acceptance probability.
* `veil_eq_repZK`: VEIL over `mask` is Flock's deployed `--zk` repetition (`ZkSession.repZK`), game for game: the same
  messages, coins and verdict.
* `veil_rep_sound`: one masked Flock repetition from a doomed start accepts with probability at most
  `padRepError + C.error δ`. `rep_sound` is the same for the deployed game `ZkSession.repZK`, which the deployed
  table's soundness calls.

## Scope

One masked repetition is `veil (C.inner (triple tr)) (mask …)`: the prover sends the pads words `Ch, Cμ` (whole: the oracle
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

open Verity Verity.Game FlockSoundness FlockSoundness.Game Model Accounting
open scoped ENNReal NNReal

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]

/-- Flock's affine form as VEIL's. -/
def lin {s : ℕ} (ℓ : Discharge.ZkSession.Lin F s) : Lin F s := ⟨ℓ.coef, ℓ.const⟩

/-- Flock's product-pad indices as VEIL's. -/
def triple {s : ℕ} (tr : Discharge.ZkSession.Triple s) : Triple s := ⟨tr.fa, tr.fb, tr.ab, tr.tx, tr.ty, tr.tw⟩

/-- Flock's rows and verdict as VEIL's. -/
def rows {s n : ℕ} (o : (Fin n → Discharge.ZkSession.Lin F s) × Bool) : (Fin n → Lin F s) × Bool :=
  (fun k => lin (o.1 k), o.2)

omit [Fintype F] [DecidableEq F] in
theorem eval_lin {s : ℕ} (ℓ : Discharge.ZkSession.Lin F s) (h : Fin s → F) : (lin ℓ).eval h = ℓ.eval h := rfl

/-- Flock's masked rep as a VEIL masked phase: each algebraic message masked by its own pad (`P`, `PA`), the product pads
named by `tr`. Its seven rows are the clear checks the verifier can no longer make. -/
noncomputable def mask (A : Arith F K) {np e : ℕ} (P : Discharge.ZkSession.Pads0 np e)
    (PA : Discharge.ZkSession.PadsA np) (tr : Discharge.ZkSession.Triple np) (S : Statement) (sch : Schedule)
    (hm : 13 ≤ S.m) (t : ℕ) (c₀ : F) (r : ℕ) (C₀ : Oracle F) (extra : List (Claim F S.m)) : MaskedPhase F np 7 :=
  (Discharge.ZkSession.repMaskedZK A P PA tr S sch hm t c₀ r C₀ extra).map rows

/-- **Flock's coupling.** The masked rep is coupled to the clear rep at the clear rep's acceptance probability. -/
theorem mask_coupled (A : Arith F K) (hA : A.Correct) {np e : ℕ} (P : Discharge.ZkSession.Pads0 np e)
    (PA : Discharge.ZkSession.PadsA np) (tr : Discharge.ZkSession.Triple np) (S : Statement) (sch : Schedule)
    (hm : 13 ≤ S.m) (t : ℕ) (c₀ : F) (r : ℕ) (C₀ : Oracle F) (extra : List (Claim F S.m)) :
    Coupled (mask A P PA tr S sch hm t c₀ r C₀ extra) (triple tr)
      (value (· = true) (repPad A S sch hm t c₀ e r C₀ extra)) := fun h htr => by
  rw [mask, value_map]
  exact Discharge.ZkSession.repMaskedZK_couple A hA P PA tr S sch hm t c₀ r C₀ extra h htr

omit [Fintype F] [DecidableEq F] in
/-- Flock's sacrifice rows are VEIL's under the translation. -/
theorem tripleRows_lin {s : ℕ} (tr : Discharge.ZkSession.Triple s) (ε ρ σ : F) :
    tripleRows (triple tr) ε ρ σ = fun k => lin (Discharge.ZkSession.tripleRows tr ε ρ σ k) := by
  funext k
  fin_cases k <;> rfl

omit [Field F] [Fintype F] [DecidableEq F] in
theorem append_lin {s n : ℕ} (R : Fin n → Discharge.ZkSession.Lin F s) (R' : Fin 3 → Discharge.ZkSession.Lin F s) :
    Fin.append (fun k => lin (R k)) (fun k => lin (R' k)) = fun k => lin (Fin.append R R' k) := by
  funext k
  refine Fin.addCases (fun i => ?_) (fun i => ?_) k <;> simp

omit [Fintype F] [DecidableEq F] in
/-- VEIL's final check on Flock's translated rows is Flock's. -/
theorem innerCheck_lin {N s nP q n : ℕ} (dom : Fin N ↪ F) (pos : F → Fin N)
    (rows : Fin n → Discharge.ZkSession.Lin F s) (tr : Discharge.ZkSession.Triple s) (Ch Cμ : Fin N → F) (ε : F)
    (ρσ : F × F) (γ : Fin (n + 3) → F) (τ β : F) (y : Fin (s + nP) → F) (w : Fin q → F) :
    innerCheck dom pos (fun k => lin (rows k)) (triple tr) Ch Cμ ε ρσ γ τ β y w ↔
      Discharge.ZkSession.innerCheck dom pos rows tr Ch Cμ ε ρσ γ τ β y w := by
  unfold innerCheck Discharge.ZkSession.innerCheck
  rw [tripleRows_lin, append_lin]
  exact Iff.rfl

/-- VEIL's inner proof on Flock's translated rows is Flock's, coin for coin. -/
theorem innerGame_lin {s n : ℕ} (C : PadCode F s) (rows : Fin n → Discharge.ZkSession.Lin F s)
    (tr : Discharge.ZkSession.Triple s) (Ch Cμ : Fin C.N → F) :
    innerGame C (fun k => lin (rows k)) (triple tr) Ch Cμ =
      Discharge.ZkSession.innerGame C.dom s C.nP C.q C.pos rows tr Ch Cμ := by
  unfold innerGame Discharge.ZkSession.innerGame
  simp only [innerCheck_lin]

/-- **The game VEIL analyzes is Flock's deployed `--zk` repetition.** VEIL over Flock's masked phase, with the pads code
`C`, is `ZkSession.repZK` at `C`'s parameters: the same messages, coins and verdict at every node. -/
theorem veil_eq_repZK {s n : ℕ} (C : PadCode F s) (tr : Discharge.ZkSession.Triple s)
    (phase : Game ((Fin n → Discharge.ZkSession.Lin F s) × Bool)) :
    veil (C.inner (triple tr)) (phase.map rows) = Discharge.ZkSession.repZK C.dom s C.nP C.q C.pos tr phase := by
  unfold veil Discharge.ZkSession.repZK PadCode.inner
  simp only [bind_eq, recv, bind_send, bind_ret, Game.map, Verity.Game.bind_assoc, rows, innerGame_lin]

/-- **One masked Flock repetition is sound**: from a doomed start, at most the clear rep's error plus the inner proof's.
-/
theorem veil_rep_sound (A : Arith F K) (hA : A.Correct) (S : Statement) (sch : Schedule)
    (hshape : 2 ≤ sch.levels.length ∧ (sch.levels.headD default).lanes = sch.k0 ∧
      sch.m - 7 = sch.k0 + (sch.levels.headD default).logCols ∧
        levelsChained sch.levels sch.ext = true)
    (hmsch : sch.m = S.m) (hm : 13 ≤ S.m) (t : ℕ) (hpad : PadOK sch.level₀ t) (c₀ : F)
    (e r mPts : ℕ) (C₀ : Oracle F) (extra : List (Claim F S.m))
    (hextra : extra.length = 2 * S.regions.length)
    (hdoom : RepDoomedW A S sch (padWits A sch t c₀ C₀) extra)
    {np : ℕ} (P : Discharge.ZkSession.Pads0 np e) (PA : Discharge.ZkSession.PadsA np)
    (tr : Discharge.ZkSession.Triple np) (C : PadCode F np) [NeZero (np + C.nP)] (δ : ℝ≥0) (hC : C.Valid δ) :
    value (· = true) (veil (C.inner (triple tr)) (mask A P PA tr S sch hm t c₀ r C₀ extra)) ≤
      ENNReal.ofReal (padRepError sch (S.shape mPts) t e) + C.error δ :=
  have := hA.charTwo
  veil_sound _ (triple tr) _ _ (C.inner_sound δ hC (triple tr)) _ _ fun h htr =>
    (mask_coupled A hA P PA tr S sch hm t c₀ r C₀ extra h htr).trans
      (rep_sound_pad A hA S sch hshape hmsch hm t hpad c₀ e r mPts C₀ extra hextra hdoom)

/-- **One deployed `--zk` repetition is sound**: `veil_rep_sound` read through `veil_eq_repZK`, the inner proof's error
written as the deployed `εInner`. -/
theorem rep_sound (A : Arith F K) (hA : A.Correct) (S : Statement) (sch : Schedule)
    (hshape : 2 ≤ sch.levels.length ∧ (sch.levels.headD default).lanes = sch.k0 ∧
      sch.m - 7 = sch.k0 + (sch.levels.headD default).logCols ∧
        levelsChained sch.levels sch.ext = true)
    (hmsch : sch.m = S.m) (hm : 13 ≤ S.m) (t : ℕ) (hpad : PadOK sch.level₀ t) (c₀ : F)
    (e r mPts : ℕ) (C₀ : Oracle F) (extra : List (Claim F S.m))
    (hextra : extra.length = 2 * S.regions.length)
    (hdoom : RepDoomedW A S sch (padWits A sch t c₀ C₀) extra)
    {np : ℕ} (P : Discharge.ZkSession.Pads0 np e) (PA : Discharge.ZkSession.PadsA np)
    (tr : Discharge.ZkSession.Triple np) (C : PadCode F np) [NeZero (np + C.nP)] (δ : ℝ≥0) (hC : C.Valid δ) :
    value (· = true) (Discharge.ZkSession.repZK C.dom np C.nP C.q C.pos tr
        (Discharge.ZkSession.repMaskedZK A P PA tr S sch hm t c₀ r C₀ extra)) ≤
      ENNReal.ofReal (padRepError sch (S.shape mPts) t e) + Discharge.ZkSession.εInner C.N F C.q δ := by
  rw [← veil_eq_repZK]
  exact veil_rep_sound A hA S sch hshape hmsch hm t hpad c₀ e r mPts C₀ extra hextra hdoom P PA tr C δ hC

end Veil.Flock
