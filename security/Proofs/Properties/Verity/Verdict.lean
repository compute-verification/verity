module

public import Properties.Verity.Game
public import Proofs.System.Verdict

/-!
# A composite's compiled verifier enforces its subprotocols' sets

`VerdictEnforces` at a composite's compiled verifier. The run is the causal game after the parameters, the
committed files and the commitment (`Vocab.game`), the verdict is the compiled verifier's acceptance of files that
passed the commit phase's check, the claims are the composite's subprotocols' (`Vocab.Holds`) and the errors theirs
at a strategy (`Vocab.error`), so its hypothesis on the game is `Vocab.SoundnessAt`.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u

variable {ι α : Type} [Fintype α] {d : ResourceAccounting.Device ι}

/-- **A composite's compiled verifier enforces its subprotocols' sets**: where composite `k`'s compiled verifier is
sound for its subprotocols' claims (`Vocab.SoundnessAt`) and those claims are about what the machines computed
(`Guarantees.ClaimsComputed`, each subprotocol `a` at its set `D a`), its acceptance of files that passed the commit
phase's check enforces the circuits in every `D a`, with error `δ`, in the run of the strategies whose errors add to
at most `δ`. -/
theorem Vocab.enforces (V : Vocab d α) (k : Verity.Registration.Composite) (θ : ByteArray) (F : Array ByteArray)
    (c : ByteArray) (δ : ℝ≥0∞) {C : Type u} (circuit : Game.Strategy (V.game θ F c) → Exchange → C)
    (D : Subprotocol → Exchange → Set C) (hS : V.SoundnessAt k)
    (hC : Guarantees.ClaimsComputed (V.game θ F c) (subprotocols k) (V.Holds k θ F c) circuit D) :
    (Narrowing.ofClaims (fun o => Accepts k o.sent ∧ V.Registered o.params o.files) (subprotocols k) D δ).Enforces
      (Interaction.atGame (V.game θ F c) (subprotocols k) (fun a σ => V.error a θ F c σ) δ circuit) :=
  SecurityProofs.VerdictEnforces _ _ _ _ _ δ circuit D
    (fun σ => (Game.prob_mono (fun _ ho => ⟨ho.1.1, ho.1.2, ho.2⟩) _ _).trans (hS θ F c σ)) hC

end Verity
