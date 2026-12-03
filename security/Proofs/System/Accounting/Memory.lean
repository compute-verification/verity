module

public import Definitions.System.Accounting.Memory
public import Proofs.Slowdown.SecureAudit

/-!
# Memory enforces the bits held and delivered: the proofs

`MemoryHeld` is `held_slot` and `MemoryDelivered` is `delivered_slot` at an audited run, and `PoubDelivered` is the
second at PoUB's per-run guarantee (`BandwidthOfAuditPerRun`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

theorem MemoryHeld : Guarantees.MemoryHeld := by
  intro L E ι α ΩW ΩQ ΩS _ _ _ _ _ _ _ _ _ d au F i j res c S ε hres hserver hwin hcut hsound
  exact (enforces_coins_iff _ _).2 (held_slot au.audit au.run au.usage au.registered au.registered_input au.acct
    au.chip au.mem au.cls au.hbm au.side F i j res hres hserver hwin hcut au.induced hsound)

theorem MemoryDelivered : Guarantees.MemoryDelivered := by
  intro L E ι α ΩW ΩQ ΩS _ _ _ _ _ _ _ _ _ d au F i j hw a n Q ε hserver hwin hlo hhi hchip hfar hH hsound
  exact (enforces_coins_iff _ _).2 (delivered_slot au.audit au.run au.usage au.registered au.registered_input
    au.acct au.chip au.mem au.cls au.hbm au.side F i j hw hserver hwin hlo hhi au.induced hchip hfar hH hsound)

theorem PoubDelivered : Guarantees.PoubDelivered := by
  intro L E ι α ΩW ΩS _ _ _ _ _ _ _ _ N b h s G k lam _ d au F i j hw a n hserver hwin hlo hhi hchip hfar hH hN real
  exact MemoryDelivered au F i j hw a n _ _ hserver hwin hlo hhi hchip hfar hH
    (ResourceAccounting.SecurityProofs.BandwidthOfAuditPerRun N b h s G k lam ι α ΩW ΩS d au.audit hN real)

end Slowdown.SecurityProofs
