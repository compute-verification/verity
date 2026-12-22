module

public import Proofs.Flock.Soundness.Discharge.ZkSession.Compose

/-!
# VEIL

VEIL turns an argument whose prover sends field elements into one that sends them masked. The
argument supplies a **masked phase**: it sends every algebraic message as `v + h` for a pad `h`
committed beforehand, and ends with the verdict on what the verifier still checks in the clear
together with the checks it no longer can, each an affine form (`Lin`) in the pads. VEIL
contributes the rest: commit to the pads with a Reed–Solomon code (`PadCode`), run the phase, and
prove with the inner proof that the committed pads make every row vanish and satisfy the one
product the sacrifice binds (`Triple`).

The argument proves that its masked phase is `Coupled` to its clear protocol. `veil_sound` then
bounds the transformed argument by the coupling's bound plus the inner proof's error. This is
soundness of one repetition. Knowledge soundness and zero knowledge are separate theorems.
-/

@[expose] public section

namespace Veil

open Verity Verity.Game FlockSoundness FlockSoundness.Game FlockSoundness.Discharge.ZkSession
open scoped ENNReal NNReal

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/-- A masked phase over `s` pads: the clear verdict and `n` rows that must vanish at the pads. -/
abbrev MaskedPhase (F : Type) (s n : ℕ) := Game ((Fin n → Lin F s) × Bool)

/-- Pads consistent with the product that the inner proof's sacrifice binds. -/
def Admissible {s : ℕ} (tr : Triple s) (h : Fin s → F) : Prop := h tr.ab = h tr.fa * h tr.fb

/-- **The argument's obligation.** At every admissible pad vector, the masked phase passes
with every row vanishing with probability at most `ε`. For Flock, unmasking each message at `h`
gives a clear strategy, so `ε` is the clear protocol's soundness error. -/
def Coupled {s n : ℕ} (phase : MaskedPhase F s n) (tr : Triple s) (ε : ℝ≥0∞) : Prop :=
  ∀ h, Admissible tr h → value (fun o => o.2 = true ∧ ∀ k, (o.1 k).eval h = 0) phase ≤ ε

/-- The pads commitment: a Reed–Solomon code of length `N` over `dom` on `s` pads and `nP`
random padding symbols, with `q` queries at positions `pos`. -/
structure PadCode (F : Type) (s : ℕ) where
  N : ℕ
  dom : Fin N ↪ F
  nP : ℕ
  q : ℕ
  pos : F → Fin N

/-- Query positions are no likelier than uniform, the code fits, and the analysis radius `δ`
is within the unique-decoding radius, so the inner proof names one pad vector. -/
structure PadCode.Valid {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) : Prop where
  uniform : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N
  fits : s + C.nP ≤ C.N
  unique : δ ≤ Code.relativeUniqueDecodingRadius (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F))

/-- The inner proof's soundness error at radius `δ`. -/
noncomputable def PadCode.error {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) : ℝ≥0∞ := εInner C.N F C.q δ

/-- **VEIL**: commit to the pads, run the masked phase, then the inner proof on its rows. -/
abbrev veil {s n : ℕ} (C : PadCode F s) (tr : Triple s) (phase : MaskedPhase F s n) : Game Bool :=
  repZK C.dom s C.nP C.q C.pos tr phase

/-- **Soundness of one repetition.** A coupled masked phase under VEIL accepts with probability
at most the coupling's bound plus the inner proof's error. -/
theorem veil_sound [CharP F 2] {s n : ℕ} (C : PadCode F s) [NeZero (s + C.nP)] (δ : ℝ≥0)
    (hC : C.Valid δ) (tr : Triple s) (phase : MaskedPhase F s n) (ε : ℝ≥0∞)
    (hcouple : Coupled phase tr ε) :
    value (· = true) (veil C tr phase) ≤ ε + C.error δ :=
  zk_compose C.dom s C.nP C.q C.pos hC.uniform tr δ hC.fits hC.unique phase ε hcouple

end Veil
