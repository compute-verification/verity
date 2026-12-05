module

public import Definitions.System.Accounting.Memory.Poub
public import Proofs.Model.Argument
public import Proofs.Poub.Bandwidth.AuditRO
public import Proofs.Core.Game.Basic
public import Proofs.Core.Game.Flip

/-!
# PoUB enforces the bits delivered: the proof

`PoubDeliveredRun` is the bandwidth audit's bound in its game (`Remote.AuditRO`) at each device the run is the game
against, taken to the run by PoUB's tie (`Played`): a device that read at least `k b − S − c − G b − λ` bits is one
at which the links deliver that many.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Verity.Game ResourceAccounting Slowdown.Security

theorem PoubDeliveredRun : Guarantees.PoubDeliveredRun := by
  intro L E _ α N b h S c G q s k lam _ I F i j verdict htie
  refine Verity.SecurityProofs.Played I _ _ _ _ _
    (fun A x => k * b ≤ A.ingress x.1 x.2.1 + S + c + G * b + lam) _ htie (fun A _ => ?_)
    fun A x _ hgood M (hM : A.ingress x.1 x.2.1 ≤ _) =>
      (by omega : k * b - S - c - G * b - lam ≤ A.ingress x.1 x.2.1).trans hM
  exact (Game.prob_flip _ _).trans_le ((prCoin_mono fun x hx => ⟨hx.1, lt_of_not_ge hx.2⟩).trans
    (ResourceAccounting.SecurityProofs.Remote.AuditRO N b h S c G q s k lam A))

end Slowdown.SecurityProofs
