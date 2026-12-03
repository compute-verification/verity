module

public import Definitions.System.Run
public import Proofs.Model.Subprotocol
public import Proofs.Slowdown.Secure

/-!
# A run every subprotocol accepts is not prohibited: the proof

`SystemSecure` is `Composed`, the subprotocols' properties together with their errors added, and `Secure` at each
outcome.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

theorem SystemSecure : Guarantees.SystemSecure := by
  intro L E _ _ α g world ps F x_s x_b x_w y_b hw tb sh Y hOn htb hY hH henf hA
  exact Sound.mono (Verity.SecurityProofs.Composed g world ps henf) (fun _ h => h)
    (fun a hD => Secure F _ _ _ _ hw tb sh (Y a) hOn htb (hY a) (world a) ⟨hH a, hA a _ hD (hH a)⟩) le_rfl

end Slowdown.SecurityProofs
