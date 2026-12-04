module

public import Definitions.System.Accounting.Wipe
public import Proofs.Pous.StreamedWipe.Bound
public import Proofs.Core.Game.Basic

/-!
# The wipe enforces what a server carries across it: the proof

`WipeCarried` is the wipe game's bound (`PousStreamedWipe.streamed_wipe`) at each prover the run is the game
against, averaged over everything else the run draws.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Verity.Game Pous Slowdown.Security

theorem WipeCarried : Guarantees.WipeCarried := by
  intro L E _ α I F i j verdict s N k b q M Eg κ g prf adv h P
  obtain ⟨Ξ, _, _, W, out, hrun, hW⟩ := h P
  change Game.value (fun a => verdict a ∧ ¬ I.circuit P a ∈ CarriedAtMost F i j s) (I.run P) ≤ _
  rw [hrun]
  refine (avg_mono fun ξ => ?_).trans (avg_const _).le
  have hwin : prCoin (fun x : (Bits q × (Fin k → Fin N)) × Bits κ =>
      StreamedWipe.wipeDistinguisher (W ξ) (x.1, prf x.2)) ≤ StreamedWipe.bound N k b q M Eg g + adv :=
    (PousStreamedWipe.streamed_wipe N k b q M Eg κ g prf (W ξ)).trans (add_le_add le_rfl (hW ξ).1)
  exact (prCoin_mono fun x hx => ⟨((hW ξ).2 x).1 hx.1, ((hW ξ).2 x).2 hx.2⟩).trans hwin

end Slowdown.SecurityProofs
