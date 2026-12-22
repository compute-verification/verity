module

public import Proofs.Veil.Inner
import Proofs.Core.Game.Basic
import Proofs.Core.Game.Interleave

/-!
# VEIL: masking an argument's algebraic messages

VEIL makes one repetition of an argument zero-knowledge by sending every algebraic message `v` as `v + h` under a pad
`h`. The prover commits to its pads first; the masked phase then leaves a list of affine forms in the pads (its rows)
that must vanish for the clear checks to pass; and the inner argument shows they do: `veil inner phase`.

## What `veil` needs of its two inputs

* **The masked phase** (`MaskedPhase`) with its **coupling** to the clear protocol (`Coupled`): at every admissible pad
  vector, the masked phase passes with vanishing rows no more often than the clear protocol's soundness error `ε`.
* **The inner argument** (`Inner`: a commitment type and a game on the rows) with its **soundness** (`Inner.Sound`): a
  commitment names at most one pad vector, and unless it names admissible pads at which every row vanishes the game
  accepts with probability at most `err`.

`veil_sound` is what VEIL preserves: soundness of one repetition, at `ε + err`. The commitment names one pad vector and
the coupling bounds the masked phase there. What VEIL establishes, special honest-verifier zero knowledge, is
`Hiding.lean`'s `MaskedRun.shvzk`, against the honest masked phase and the inner argument's two views.

## The inner argument over the pads code

`PadCode.inner` is the inner argument VEIL runs (`innerGame` against the two pads words), and `PadCode.inner_sound` its
`Inner.Sound`: the pads named are those of the message within the analysis radius `δ` of the first word (`PadCode.names`,
one by unique decoding, which is the code's distance), and the error is `PadCode.error δ`.
-/

@[expose] public section

namespace Veil

open Verity Verity.Game
open scoped ENNReal NNReal

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/-- A masked phase over `s` pads: the clear verdict and `n` rows that must vanish at the pads. -/
abbrev MaskedPhase (F : Type) (s n : ℕ) := Game ((Fin n → Lin F s) × Bool)

/-- Pads consistent with the product that the inner proof's sacrifice binds. -/
def Admissible {s : ℕ} (tr : Triple s) (h : Fin s → F) : Prop := h tr.ab = h tr.fa * h tr.fb

/-- **The construction's obligation.** At every admissible pad vector, the masked phase passes with every row
vanishing with probability at most `ε`. For Flock, unmasking each message at `h` gives a clear strategy, so `ε` is the
clear protocol's soundness error. -/
def Coupled {s n : ℕ} (phase : MaskedPhase F s n) (tr : Triple s) (ε : ℝ≥0∞) : Prop :=
  ∀ h, Admissible tr h → value (fun o => o.2 = true ∧ ∀ k, (o.1 k).eval h = 0) phase ≤ ε

/-- **An inner argument** for `n` rows over `s` pads: what the prover commits its pads with, and the game that argues
the rows vanish at the committed pads. -/
structure Inner (F : Type) (s n : ℕ) where
  Com : Type
  game : Com → (Fin n → Lin F s) → Game Bool

/-- **What soundness needs of the inner argument.** A commitment names at most one pad vector, and unless it names
admissible pads at which every row vanishes, the argument accepts with probability at most `err`. -/
structure Inner.Sound {s n : ℕ} (I : Inner F s n) (tr : Triple s) (names : I.Com → (Fin s → F) → Prop)
    (err : ℝ≥0∞) : Prop where
  unique : ∀ W h h', names W h → names W h' → h = h'
  sound : ∀ W rows, (¬ ∃ h, names W h ∧ Admissible tr h ∧ ∀ k, (rows k).eval h = 0) →
    value (· = true) (I.game W rows) ≤ err

/-- **VEIL**: commit to the pads, run the masked phase, then the inner argument on its rows. -/
def veil {s n : ℕ} (I : Inner F s n) (phase : MaskedPhase F s n) : Game Bool := do
  let W ← recv I.Com
  let o ← phase
  let b ← I.game W o.1
  pure (o.2 && b)

omit [Fintype F] [DecidableEq F] in
/-- **What VEIL preserves: soundness of one repetition.** A coupled masked phase under VEIL accepts with probability at
most the coupling's bound plus the inner argument's error. -/
theorem veil_sound {s n : ℕ} (I : Inner F s n) (tr : Triple s) (names : I.Com → (Fin s → F) → Prop) (err : ℝ≥0∞)
    (hI : I.Sound tr names err) (phase : MaskedPhase F s n) (ε : ℝ≥0∞) (hcouple : Coupled phase tr ε) :
    value (· = true) (veil I phase) ≤ ε + err := by
  classical
  unfold veil
  simp only [bind_eq, recv, bind_send, bind_ret, value_send]
  refine iSup_le fun W => ?_
  refine (value_bind_le phase _ _
    (fun o => ¬ (o.2 = true ∧ ∃ h, names W h ∧ Admissible tr h ∧ ∀ k, (o.1 k).eval h = 0)) err ?_).trans ?_
  · intro o ho
    rw [show ((I.game W o.1).bind fun b => (pure (o.2 && b) : Game Bool)) =
        (I.game W o.1).map (fun b => o.2 && b) from rfl, value_map]
    by_cases hv : o.2 = true
    · refine le_trans (value_mono (fun b hb => ?_) _) (hI.sound W o.1 fun hg => ho ⟨hv, hg⟩)
      simpa [hv] using hb
    · refine le_trans (value_mono (q := fun _ => False) (fun b hb => ?_) _) ?_
      · simp only [Bool.and_eq_true] at hb
        exact hv hb.1
      · rw [value_false]
        exact zero_le
  · refine add_le_add_left ?_ _
    by_cases hdec : ∃ h, names W h ∧ Admissible tr h
    · obtain ⟨h, hn, hadm⟩ := hdec
      refine le_trans (value_mono (fun o ho => ⟨(not_not.1 ho).1, ?_⟩) phase) (hcouple h hadm)
      obtain ⟨h', hn', _, hrows⟩ := (not_not.1 ho).2
      rw [hI.unique W h h' hn hn']
      exact hrows
    · refine le_trans (value_mono (q := fun _ => False) (fun o ho => ?_) phase) ?_
      · obtain ⟨h', hn', hadm', _⟩ := (not_not.1 ho).2
        exact hdec ⟨h', hn', hadm'⟩
      · rw [value_false]
        exact zero_le

/-! ## The inner argument over the pads code -/

/-- **VEIL's inner argument**: the prover commits to its pads with the two pads words, and `innerGame` argues the rows
and the sacrifice's product on them. -/
def PadCode.inner {s n : ℕ} (C : PadCode F s) (tr : Triple s) : Inner F s n :=
  ⟨(Fin C.N → F) × (Fin C.N → F), fun W rows => innerGame C rows tr W.1 W.2⟩

/-- The pads the committed words name at the analysis radius `δ`: those of a message whose encoding is within `δ` of the
first word. -/
def PadCode.names {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) (W : (Fin C.N → F) × (Fin C.N → F)) (h : Fin s → F) : Prop :=
  ∃ m : Fin (s + C.nP) → F, Agree δ W.1 (enc C.dom m) ∧ head m = h

/-- **The inner argument over the pads code is sound**: within the unique-decoding radius the words name one pad vector,
and `inner_sound` bounds acceptance when it is not admissible with every row vanishing. -/
theorem PadCode.inner_sound [CharP F 2] {s n : ℕ} (C : PadCode F s) [NeZero (s + C.nP)] (δ : ℝ≥0) (hC : C.Valid δ)
    (tr : Triple s) : (C.inner tr : Inner F s n).Sound tr (C.names δ) (C.error δ) := by
  have : NeZero C.N := ⟨by have := NeZero.ne (s + C.nP); have := hC.fits; omega⟩
  have hud := udr_bound C.dom hC.fits δ hC.unique
  have hNpos : (0 : ℝ) < C.N := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne C.N)
  have hδ1 : δ ≤ 1 := by
    rw [← NNReal.coe_le_coe, NNReal.coe_one]
    nlinarith
  refine ⟨fun W h h' hn hn' => ?_, fun W rows hng => Veil.inner_sound C δ hC rows tr W.1 W.2 fun hg => hng ?_⟩
  · obtain ⟨m, hm, rfl⟩ := hn
    obtain ⟨m', hm', rfl⟩ := hn'
    rw [agree_unique C.dom hC.fits δ hδ1 hud hm hm']
  · obtain ⟨m, hm, hrows, hab⟩ := hg
    exact ⟨head m, ⟨m, hm, rfl⟩, hab, hrows⟩

end Veil
