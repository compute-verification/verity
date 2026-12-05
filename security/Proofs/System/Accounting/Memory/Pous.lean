module

public import Definitions.System.Accounting.Memory.Pous
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Audit

/-!
# PoUS enforces the bits held: the proofs

`MemoryHeld` is `held_slot` at an audited run. `MemoryHeldRun` is it at each program's audited run (`AuditOver`),
and `MemoryRegisteredRun` the same where the capacity account's gates are registered inputs: the bits of them held
are among the registered inputs held.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

theorem MemoryHeld : Guarantees.MemoryHeld := by
  intro L E ι α ΩW ΩQ ΩS _ _ _ _ _ _ _ _ _ d au F i j res c S ε hres hserver hwin hcut hsound
  exact (enforces_coins_iff _ _).2 (held_slot au.audit au.run au.usage au.registered au.registered_input au.acct
    au.chip au.mem au.cls au.hbm au.side F i j res hres hserver hwin hcut au.induced hsound)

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

end Slowdown.SecurityProofs
