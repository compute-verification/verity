module

public import Proofs.Flock.Soundness.Discharge.ZkSession.Inner
public import Proofs.Veil.Sound

/-!
# A masked rep followed by the inner proof (live/PROTOCOL.md §5, VEIL Lemma 4.3)

Under `--zk` a rep starts by committing its pads (`Ch, Cμ`, §3), runs its masked phases, which end with the rows the
verifier could not check itself (affine forms in the pads, §4), and closes with the inner proof on those rows (§5).
`repZK phase` is that composition for any masked phase `phase : Game (rows × verdict)`; the verdict is what the
verifier still checks in the clear.

`zk_compose`: if for every pad vector `h` with `h_ab = h_fa·h_fb` the masked phase ends with a true verdict and rows
vanishing at `h` with probability at most `ε` (the coupling: VEIL's "`v' − h` is a prover strategy for the unmasked
protocol", which bounds it by the clear protocol's soundness), then the rep accepts with probability at most
`ε + εInner`. `repZK` is `Veil.veil` over the pads code with fields `dom, nP, q, pos`, and `zk_compose` is
`Veil.veil_sound` at `Veil.PadCode.inner_sound`, where the proof is.
-/

@[expose] public section

namespace FlockSoundness.Discharge.ZkSession

open Game Code
open scoped ENNReal NNReal

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

/-- **A `--zk` rep**: the pads commitment, the masked phase, and the inner proof on the phase's rows. -/
def repZK {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N) {nA : ℕ} (tr : Triple s)
    (phase : Game ((Fin nA → Lin F s) × Bool)) : Game Bool := do
  let C ← recv ((Fin N → F) × (Fin N → F))
  let o ← phase
  let b ← innerGame dom s nP q pos o.1 tr C.1 C.2
  pure (o.2 && b)

/-- **Composition.** If the masked phase, at every pad vector whose product pad is the product, ends with a true verdict
and vanishing rows with probability at most `ε`, the `--zk` rep accepts with probability at most `ε + εInner`. -/
theorem zk_compose [CharP F 2] {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) [NeZero (s + nP)] (pos : F → Fin N)
    (hpos : ∀ D : Finset (Fin N), prCoin (fun x => pos x ∈ D) ≤ (D.card : ℝ≥0∞) / N)
    {nA : ℕ} (tr : Triple s) (δ : ℝ≥0) (hL : s + nP ≤ N)
    (hδ : δ ≤ relativeUniqueDecodingRadius (ReedSolomon.code dom (s + nP) : Set (Fin N → F)))
    (phase : Game ((Fin nA → Lin F s) × Bool)) (ε : ℝ≥0∞)
    (hcouple : ∀ h : Fin s → F, h tr.ab = h tr.fa * h tr.fb →
      value (fun o => o.2 = true ∧ ∀ k, (o.1 k).eval h = 0) phase ≤ ε) :
    value (· = true) (repZK dom s nP q pos tr phase) ≤ ε + εInner N F q δ :=
  Veil.veil_sound _ tr _ _ (Veil.PadCode.inner_sound ⟨N, dom, nP, q, pos⟩ δ ⟨hpos, hL, hδ⟩ tr) phase ε hcouple

end FlockSoundness.Discharge.ZkSession
