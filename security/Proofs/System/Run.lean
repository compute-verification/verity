module

public import Definitions.System.Run
public import Proofs.Model.Subprotocol
public import Proofs.Slowdown.Secure

/-!
# A run every subprotocol accepts is not prohibited: the proofs

`TrainingBounded` is `Secure` at the shared amounts the policy's clause gives. `SystemSecure` is the security
argument (`Argument`) at the subprotocols together (`Composed`), with `TrainingBounded` as its exclusion.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

theorem TrainingBounded : Guarantees.TrainingBounded := by
  intro L E _ _ F x_s x_b x_w y_b hw tb sh Y hOn htb hY M hH hA hS ⟨sh', c, emb, T, start, hT, hc⟩
  exact Secure F x_s x_b x_w y_b hw tb sh Y hOn htb hY M ⟨hH, hA⟩ ⟨c, emb, T, start, hS sh' c emb T start hT, hc⟩

theorem SystemSecure : Guarantees.SystemSecure := by
  intro L E _ _ α g world ps F x_s x_b x_w y_b hw tb sh Y hOn htb hY henf hD
  exact Verity.SecurityProofs.Argument g world (Subprotocol.all ps) (H hw) (fun a => Prohibited F tb (Y a))
    (Verity.SecurityProofs.Composed g world ps henf)
    (fun a M hM hH => TrainingBounded F _ _ _ _ hw tb sh (Y a) hOn htb (hY a) M hH (hD a M hM hH).1 (hD a M hM hH).2)

end Slowdown.SecurityProofs
