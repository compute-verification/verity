module

public import Definitions.System.Run
public import Proofs.Model.Subprotocol
public import Proofs.Slowdown.Secure

/-!
# A run every subprotocol accepts is not prohibited: the proof

`SystemSecure` is the security argument (`Argument`) at the subprotocols together (`Composed`), with `Secure` as
its exclusion.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

theorem SystemSecure : Guarantees.SystemSecure := by
  intro L E _ _ α g world ps F x_s x_b x_w y_b hw tb sh Y hOn htb hY henf hA
  exact Verity.SecurityProofs.Argument g world (Subprotocol.all ps) (H hw) (fun a => B F tb sh (Y a))
    (Verity.SecurityProofs.Composed g world ps henf)
    (fun a M hD hH => Secure F _ _ _ _ hw tb sh (Y a) hOn htb (hY a) M ⟨hH, hA a M hD hH⟩)

end Slowdown.SecurityProofs
