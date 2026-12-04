module

public import Definitions.System.Run
public import Proofs.Model.Argument
public import Proofs.Model.Secure
public import Proofs.Model.Circuits

/-!
# A run every subprotocol accepts is not prohibited: the proofs

`SystemSecure` is the security argument (`Argument`) at the subprotocols together (`Composed`), with
`TrainingBounded` as its exclusion, and `WorkSecure` the same with `WorkBounded`.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

theorem SystemSecure : Guarantees.SystemSecure := by
  intro L E _ _ α I ps F x_s x_b x_w y_b hw tb sh Y hOn htb hY henf hD P
  exact Verity.SecurityProofs.Argument I (Narrowing.all ps) (H hw) (fun a => Prohibited F tb (Y a))
    (Verity.SecurityProofs.Composed I ps henf)
    (fun a M hM hH => TrainingBounded F _ _ _ _ hw tb sh (Y a) hOn htb (hY a) M hH (hD a M hM hH).1 (hD a M hM hH).2)
    P

theorem WorkSecure : Guarantees.WorkSecure := by
  intro L E _ α I ps F x_w hw tb sh Y hOn hF hY henf hD P
  exact Verity.SecurityProofs.Argument I (Narrowing.all ps) (WorkWithin hw) (fun a => Prohibited F tb (Y a))
    (Verity.SecurityProofs.Composed I ps henf)
    (fun a M hM hH => WorkBounded F (x_w a) hw tb sh (Y a) hOn hF (hY a) M hH (hD a M hM hH).1 (hD a M hM hH).2) P

theorem NoTraining : Guarantees.NoTraining := by
  intro L E _ α I ps F hw c k n f x_w βw βx b o Y hOn hβw hβx hb ho hY henf hD P
  exact Verity.SecurityProofs.Argument I (Narrowing.all ps) (WorkWithin hw ∩ Priced ∩ FanInAtMost f)
    (fun _ => TrainingCircuit F k βw βx b o Y) (Verity.SecurityProofs.Composed I ps henf)
    (fun a M hM hH => InferenceBounded F c k n f _ βw βx b o Y hβw hβx hb ho hY M (hD a M hM).1
      (WorkAccounted F hw x_w hOn M hH.1.1 hH.1.2 (hD a M hM).2) hH.2) P

end Slowdown.SecurityProofs
