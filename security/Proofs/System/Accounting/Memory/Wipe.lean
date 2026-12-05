module

public import Definitions.System.Accounting.Memory.Wipe
public import Proofs.Pous.StreamedWipe.Bound
public import Proofs.Core.Game.Basic
public import Proofs.Core.Game.Flip
public import Proofs.Model.Argument

/-!
# The wipe enforces what a server carries across it: the proof

`WipeCarried` is the wipe game's bound (`PousStreamedWipe.streamed_wipe`) at each prover the run is the game
against, taken to the run by the wipe's tie (`Played`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Verity.Game Pous Slowdown.Security

theorem WipeCarried : Guarantees.WipeCarried := by
  intro L E _ α I F i j verdict s N k b q M Eg κ g _ prf adv h
  refine Verity.SecurityProofs.Played I _ _ _ _ _ (fun W x => ¬ StreamedWipe.Keeps W x.1.1 (prf x.2) x.1.2) _ h
    (fun W hW => ?_) fun W x _ hgood C hC => by_contra fun hn => hgood (hC hn)
  refine (Game.prob_flip _ _).trans_le ((prCoin_mono fun x hx => ?_).trans
    ((PousStreamedWipe.streamed_wipe N k b q M Eg κ g prf W).trans (add_le_add le_rfl hW)))
  exact ⟨hx.1, not_not.1 hx.2⟩

end Slowdown.SecurityProofs
