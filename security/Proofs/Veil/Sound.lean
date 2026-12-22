module

public import Proofs.Veil.Inner
import Proofs.Core.Game.Basic
import Proofs.Core.Game.Interleave

/-!
# VEIL: masking an argument's algebraic messages

VEIL makes one repetition of an argument zero-knowledge by sending every algebraic message `v` as `v + h` under a pad
`h`. The prover commits to its pads first (`PadCode`); the masked phase then leaves a list of affine forms in the pads
(its rows) that must vanish for the clear checks to pass; and the inner proof (`innerGame`) shows they do.

The construction supplies one thing, its **masked phase**, and one obligation, its **coupling** (`Coupled`): at every
admissible pad vector, the masked phase passes with vanishing rows no more often than the clear protocol's soundness
error. `veil_sound` then bounds VEIL's acceptance by that error plus the inner proof's (`PadCode.error`): the inner proof
names one pad vector, the unique decoding of the committed word, and the coupling bounds the masked phase there.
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

/-- **VEIL**: commit to the pads, run the masked phase, then the inner proof on its rows. -/
def veil {s n : ℕ} (C : PadCode F s) (tr : Triple s) (phase : MaskedPhase F s n) : Game Bool := do
  let words ← recv ((Fin C.N → F) × (Fin C.N → F))
  let o ← phase
  let b ← innerGame C o.1 tr words.1 words.2
  pure (o.2 && b)

/-- **Soundness of one repetition.** A coupled masked phase under VEIL accepts with probability at most the coupling's
bound plus the inner proof's error. -/
theorem veil_sound [CharP F 2] {s n : ℕ} (C : PadCode F s) [NeZero (s + C.nP)] (δ : ℝ≥0) (hC : C.Valid δ)
    (tr : Triple s) (phase : MaskedPhase F s n) (ε : ℝ≥0∞) (hcouple : Coupled phase tr ε) :
    value (· = true) (veil C tr phase) ≤ ε + C.error δ := by
  classical
  have : NeZero C.N := ⟨by have := NeZero.ne (s + C.nP); have := hC.fits; omega⟩
  have hud := udr_bound C.dom hC.fits δ hC.unique
  have hNpos : (0 : ℝ) < C.N := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne C.N)
  have hδ1 : δ ≤ 1 := by
    rw [← NNReal.coe_le_coe, NNReal.coe_one]
    nlinarith
  unfold veil
  simp only [bind_eq, recv, bind_send, bind_ret, value_send]
  refine iSup_le fun W => ?_
  refine (value_bind_le phase _ _ (fun o => ¬ (o.2 = true ∧ InnerGood C o.1 tr δ W.1)) (C.error δ) ?_).trans ?_
  · intro o ho
    rw [show ((innerGame C o.1 tr W.1 W.2).bind fun b => (pure (o.2 && b) : Game Bool)) =
        (innerGame C o.1 tr W.1 W.2).map (fun b => o.2 && b) from rfl, value_map]
    by_cases hv : o.2 = true
    · have hng : ¬ InnerGood C o.1 tr δ W.1 := fun hg => ho ⟨hv, hg⟩
      refine le_trans (value_mono (fun b hb => ?_) _) (inner_sound C δ hC o.1 tr W.1 W.2 hng)
      simpa [hv] using hb
    · refine le_trans (value_mono (q := fun _ => False) (fun b hb => ?_) _) ?_
      · simp only [Bool.and_eq_true] at hb
        exact hv hb.1
      · rw [value_false]
        exact zero_le
  · refine add_le_add_left ?_ _
    by_cases hdec : ∃ m : Fin (s + C.nP) → F, Agree δ W.1 (enc C.dom m) ∧ head m tr.ab = head m tr.fa * head m tr.fb
    · obtain ⟨m, hm, hab⟩ := hdec
      refine le_trans (value_mono (fun o ho => ⟨(not_not.1 ho).1, ?_⟩) phase) (hcouple (head m) hab)
      obtain ⟨m', hm', hrows, _⟩ := (not_not.1 ho).2
      rw [agree_unique C.dom hC.fits δ hδ1 hud hm hm']
      exact hrows
    · refine le_trans (value_mono (q := fun _ => False) (fun o ho => ?_) phase) ?_
      · obtain ⟨m', hm', _, hab'⟩ := (not_not.1 ho).2
        exact hdec ⟨m', hm', hab'⟩
      · rw [value_false]
        exact zero_le

end Veil
