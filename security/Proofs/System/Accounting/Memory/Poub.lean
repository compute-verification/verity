module

public import Definitions.System.Accounting.Memory.Poub
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Audit

/-!
# PoUB enforces the bits delivered: the proofs

`MemoryDelivered` is `delivered_slot` at an audited run, and `MemoryDeliveredRun` is it at each program's audited
run (`AuditOver`). `bandwidthAudited_of_poub` gives each program's audited run PoUB's per-run guarantee
(`BandwidthOfAuditPerRun`), and `PoubDeliveredRun` is `MemoryDeliveredRun` there.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

universe v

theorem MemoryDelivered : Guarantees.MemoryDelivered := by
  intro L E ι α ΩW ΩQ ΩS _ _ _ _ _ _ _ _ _ d au F i j hw a n Q ε hserver hwin hlo hhi hchip hfar hH hsound
  exact (enforces_coins_iff _ _).2 (delivered_slot au.audit au.run au.usage au.registered au.registered_input
    au.acct au.chip au.mem au.cls au.hbm au.side F i j hw hserver hwin hlo hhi au.induced hchip hfar hH hsound)

theorem MemoryDeliveredRun : Guarantees.MemoryDeliveredRun := by
  intro L E α₀ _ I F i j hw verdict amount ε h
  refine AuditOver I _ .bandwidth fun P => ?_
  obtain ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, a, n, Q, hat, hc, hv, ham, hserver, hwin,
    hlo, hhi, hchip, hfar, hH, hsound⟩ := h P
  exact ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, .bandwidth,
    fun _ => DeliveredAtLeast F i j ⌈Q⌉₊, ε, hat, hc, hv, fun ω M hM => (ham ω).trans hM, le_rfl,
    MemoryDelivered au F i j hw a n Q ε hserver hwin hlo hhi hchip hfar hH hsound⟩

/-- **PoUB's audit of the machines is an audit of bandwidth**: where the run is PoUB's audit of the machines at the
window (`PoubAudited`), each program's audited run has the bandwidth audit's per-run guarantee, so the run is
audited for bandwidth (`BandwidthAudited`). -/
theorem bandwidthAudited_of_poub {L : Type*} {E α₀ : Type} [DecidableEq L]
    {I : Interaction.{_, v} α₀ (Computation L E)} {F : Frame L} {i : Fin F.n} {j : Fin F.cuts.J}
    {hw : Hardware L E} {N b h s G k lam : ℕ} [Nonempty (BandwidthCoins N b h s)] {verdict : α₀ → Prop}
    {amount : α₀ → ℕ} {q : ℕ} (hN : 0 < N) (hp : PoubAudited I F i j hw N b h s G k lam verdict amount q) :
    BandwidthAudited I F i j hw verdict amount
      ((((k - 1 : ℕ) : ℝ) / N) ^ s + (s : ℝ) / 2 ^ h + ((q.choose k : ℕ) : ℝ) / 2 ^ lam) := by
  intro P
  obtain ⟨ι, α, ΩW, ΩS, iι, iα, iα', iW, iS, nW, nS, d, au, out, a, n, hat, hc, hv, ham, hserver, hwin, hlo, hhi,
    hchip, hfar, hH, hd, ⟨real⟩⟩ := hp P
  have hsound := ResourceAccounting.SecurityProofs.BandwidthOfAuditPerRun N b h s G k lam ι α ΩW ΩS d au.audit hN
    real
  rw [hd] at hsound
  exact ⟨ι, α, ΩW, BandwidthCoins N b h s, ΩS, iα, iα', iW, inferInstance, iS, nW, inferInstance, nS, d, au, out,
    a, n, _, hat, hc, hv, ham, hserver, hwin, hlo, hhi, hchip, hfar, hH, hsound⟩

theorem PoubDeliveredRun : Guarantees.PoubDeliveredRun := by
  intro L E α₀ _ N b h s G k lam _ I F i j hw verdict amount q hN hp
  exact MemoryDeliveredRun I F i j hw verdict amount _ (bandwidthAudited_of_poub hN hp)

end Slowdown.SecurityProofs
