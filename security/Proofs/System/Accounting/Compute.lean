module

public import Definitions.System.Accounting.Compute
public import Proofs.Slowdown.SecureAudit

/-!
# Compute enforces work: the proofs

`ComputeWork` is `work_slot` at an audited run, and `PouwWork` is it at Pearl-C's per-run guarantee on the priced
sum (`ComputeOfPearlCStopPerRunPriced`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

theorem ComputeWork : Guarantees.ComputeWork := by
  intro L E ι α ΩW ΩQ ΩS _ _ _ _ _ _ _ _ _ d au F i j res a n pc pRead W ε hres hserver hwin hspan hπ hsound
  exact (enforces_coins_iff _ _).2 (work_slot au.audit au.run au.usage au.registered au.registered_input au.acct
    au.chip au.mem au.cls au.hbm au.side F i j res hres hserver hwin hspan au.induced pc hπ hsound)

theorem PouwWork : Guarantees.PouwWork := by
  intro L E _ Q R S _ _ _ _ CM hnn P D g δ hg hG U hU w κ hκ hw t εs hεs _ ι α ΩQ ΩS _ _ _ _ _ _ d au F i j res a n
    pc pRead hres hserver hwin hspan hπ hq real
  exact ComputeWork au F i j res a n pc pRead _ _ hres hserver hwin hspan hπ
    (ResourceAccounting.SecurityProofs.ComputeOfPearlCStopPerRunPriced Q R S CM hnn P D g δ hg hG U hU w κ hκ hw t εs
      hεs inferInstance ι α ΩQ ΩS d au.audit pc pRead hq real)

end Slowdown.SecurityProofs
