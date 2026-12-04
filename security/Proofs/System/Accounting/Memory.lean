module

public import Definitions.System.Accounting.Memory
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Audit

/-!
# Memory enforces the bits held and delivered: the proofs

`MemoryHeld` is `held_slot` and `MemoryDelivered` is `delivered_slot` at an audited run, and `PoubDelivered` is the
second at PoUB's per-run guarantee (`BandwidthOfAuditPerRun`). `MemoryHeldRun` and `MemoryDeliveredRun` are the two
at each program's audited run (`AuditOver`), and `MemoryRegisteredRun` the first where the capacity account's gates
are registered inputs: the bits of them held are among the registered inputs held.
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

theorem MemoryHeldRun : Guarantees.MemoryHeldRun := by
  intro L E α₀ _ I F i j verdict amount ε h
  refine AuditOver I _ .capacity fun P => ?_
  obtain ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, res, c, S, hat, hc, hv, ham, hres, hserver,
    hwin, hcut, hsound⟩ := h P
  exact ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, res, fun _ => HeldAtLeast F i j ⌈S⌉₊, ε, hat,
    hc, hv, fun ω M hM => (ham ω).trans hM, le_rfl, MemoryHeld au F i j res c S ε hres hserver hwin hcut hsound⟩

theorem MemoryRegisteredRun : Guarantees.MemoryRegisteredRun := by
  intro L E α₀ _ I F i j verdict amount ε h
  refine AuditOver I _ .capacity fun P => ?_
  obtain ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, res, c, S, hat, hc, hv, ham, hreg, hserver,
    hwin, hcut, hsound⟩ := h P
  refine ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, res,
    fun _ => RegisteredHeldAtLeast F i j ⌈S⌉₊, ε, hat, hc, hv, fun ω M hM => (ham ω).trans hM, le_rfl, ?_⟩
  refine (enforces_coins_iff _ _).2 (Sound.mono ((enforces_coins_iff _ _).1
    (MemoryHeld au F i j .capacity c S ε rfl hserver hwin hcut hsound)) (fun _ h => h) (fun ω hω => ?_) le_rfl)
  exact (show ⌈S⌉₊ ≤ _ from hω).trans (ResourceAccounting.SecurityProofs.Actual.width_mono (au.run ω).A
    (Finset.inter_subset_inter_left fun g hg => hreg ω g (Finset.mem_filter.1 hg).2))

theorem MemoryDeliveredRun : Guarantees.MemoryDeliveredRun := by
  intro L E α₀ _ I F i j hw verdict amount ε h
  refine AuditOver I _ .bandwidth fun P => ?_
  obtain ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, a, n, Q, hat, hc, hv, ham, hserver, hwin,
    hlo, hhi, hchip, hfar, hH, hsound⟩ := h P
  exact ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, .bandwidth,
    fun _ => DeliveredAtLeast F i j ⌈Q⌉₊, ε, hat, hc, hv, fun ω M hM => (ham ω).trans hM, le_rfl,
    MemoryDelivered au F i j hw a n Q ε hserver hwin hlo hhi hchip hfar hH hsound⟩

end Slowdown.SecurityProofs
