module

public import Definitions.System.Accounting.Memory.Poub
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Audit

/-!
# PoUB enforces the bits delivered: the proofs

`MemoryDelivered` is `delivered_slot` at an audited run, and `PoubDelivered` is it at PoUB's per-run guarantee
(`BandwidthOfAuditPerRun`). `MemoryDeliveredRun` is the first at each program's audited run (`AuditOver`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

theorem MemoryDelivered : Guarantees.MemoryDelivered := by
  intro L E ι α ΩW ΩQ ΩS _ _ _ _ _ _ _ _ _ d au F i j hw a n Q ε hserver hwin hlo hhi hchip hfar hH hsound
  exact (enforces_coins_iff _ _).2 (delivered_slot au.audit au.run au.usage au.registered au.registered_input
    au.acct au.chip au.mem au.cls au.hbm au.side F i j hw hserver hwin hlo hhi au.induced hchip hfar hH hsound)

theorem PoubDelivered : Guarantees.PoubDelivered := by
  intro L E ι α ΩW ΩS _ _ _ _ _ _ _ _ N b h s G k lam _ d au F i j hw a n hserver hwin hlo hhi hchip hfar hH hN real
  exact MemoryDelivered au F i j hw a n _ _ hserver hwin hlo hhi hchip hfar hH
    (ResourceAccounting.SecurityProofs.BandwidthOfAuditPerRun N b h s G k lam ι α ΩW ΩS d au.audit hN real)

theorem MemoryDeliveredRun : Guarantees.MemoryDeliveredRun := by
  intro L E α₀ _ I F i j hw verdict amount ε h
  refine AuditOver I _ .bandwidth fun P => ?_
  obtain ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, a, n, Q, hat, hc, hv, ham, hserver, hwin,
    hlo, hhi, hchip, hfar, hH, hsound⟩ := h P
  exact ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, .bandwidth,
    fun _ => DeliveredAtLeast F i j ⌈Q⌉₊, ε, hat, hc, hv, fun ω M hM => (ham ω).trans hM, le_rfl,
    MemoryDelivered au F i j hw a n Q ε hserver hwin hlo hhi hchip hfar hH hsound⟩

end Slowdown.SecurityProofs
