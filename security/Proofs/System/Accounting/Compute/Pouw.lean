module

public import Definitions.System.Accounting.Compute.Pouw
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Audit

/-!
# PoUW enforces work: the proofs

`ComputeWork` is `work_slot` at an audited run, and `ComputeWorkRun` is it at each program's audited run
(`AuditOver`). `computeAudited_of_pearlC` gives each program's audited run Pearl-C's per-run guarantee on the
priced sum (`ComputeOfPearlCStopPerRunPriced`), and `PouwWorkRun` is `ComputeWorkRun` there.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

universe v

theorem ComputeWork : Guarantees.ComputeWork := by
  intro L E ι α ΩW ΩQ ΩS _ _ _ _ _ _ _ _ _ d au F i j res a n pc pRead W ε hres hserver hwin hspan hπ hsound
  exact (enforces_coins_iff _ _).2 (work_slot au.audit au.run au.usage au.registered au.registered_input au.acct
    au.chip au.mem au.cls au.hbm au.side F i j res hres hserver hwin hspan au.induced pc hπ hsound)

theorem ComputeWorkRun : Guarantees.ComputeWorkRun := by
  intro L E α₀ _ I F i j verdict amount ε h
  refine AuditOver I _ .compute fun P => ?_
  obtain ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, res, a, n, pc, pRead, W, hat, hc, hv, ham,
    hres, hserver, hwin, hspan, hπ, hsound⟩ := h P
  exact ⟨ι, α, ΩW, ΩQ, ΩS, iα, iα', iW, iQ, iS, nW, nQ, nS, d, au, out, res,
    fun ω => WorkAtLeast F i j ⌈W - pRead * au.audit.pouwRead ω⌉₊, ε, hat, hc, hv,
    fun ω M hM => (ham ω).trans hM, le_rfl,
    ComputeWork au F i j res a n pc pRead W ε hres hserver hwin hspan hπ hsound⟩

/-- **Pearl-C's audit of the machines is an audit of work**: where the run is Pearl-C's audit of the machines at the
window (`PearlCAudited`), on a cost model with the gap property per coin, each program's audited run has the compute
audit's per-run guarantee on the priced sum, so the run is audited for work (`ComputeAudited`). -/
theorem computeAudited_of_pearlC {L : Type*} {E α₀ : Type} [DecidableEq L]
    {I : Interaction.{_, v} α₀ (Computation L E)} {F : Frame L} {i : Fin F.n} {j : Fin F.cuts.J} {Q R S : Type}
    [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S] {CM : Pouw.PearlC.CostModel Q R S}
    (hnn : ∀ (prog : CM.Prog) (H : Q → R) (U : Pouw.PearlC.Workload) (act : ℕ → Pouw.PearlC.Codes)
      (σ : Pouw.PearlC.State) (s : S), 0 ≤ CM.cost prog H U act σ s)
    {prot : Pouw.PearlC.Protocol Q R S} {D : Pouw.PearlC.Layout → Prop} {g : ℝ} {δ : ℕ → ℕ → ℝ} (hg : g < 1)
    (hG : Pouw.PearlC.GGapPerCoin CM prot D g δ) {U : Pouw.PearlC.Workload} (hU : U.InDomain prot D) {w : ℕ → ℕ}
    {κ : ℝ} (hκ : 0 ≤ κ) (hw : ∀ u < U.layout.N, prot.Wref U.layout u = κ * w u) {t : ℕ} {εs : ℝ} (hεs : εs ≤ 1)
    [Nonempty (PearlCCoins Q R S U w t)] {verdict : α₀ → Prop} {amount : α₀ → ℕ} {q : ℕ} (hq : q ≤ 2 ^ 64)
    (h : PearlCAudited I F i j CM prot U w t verdict amount
      ((1 - g) * (1 - εs) * ∑ u ∈ Finset.range U.layout.N, prot.Wref U.layout u) q) :
    ComputeAudited I F i j verdict amount ((1 - εs) ^ t + δ q U.layout.N) := by
  intro P
  obtain ⟨ι, α, ΩQ, ΩS, iα, iα', iQ, iS, nQ, nS, d, au, out, res, a, n, pc, pRead, hat, hc, hv, ham, hres, hserver,
    hwin, hspan, hπ, hd, ⟨real⟩⟩ := h P
  have hsound := ResourceAccounting.SecurityProofs.ComputeOfPearlCStopPerRunPriced Q R S CM hnn prot D g δ hg hG U
    hU w κ hκ hw t εs hεs inferInstance ι α ΩQ ΩS d au.audit pc pRead (hd ▸ hq) real
  rw [hd] at hsound
  exact ⟨ι, α, PearlCCoins Q R S U w t, ΩQ, ΩS, iα, iα', inferInstance, iQ, iS, inferInstance, nQ, nS, d, au, out,
    res, a, n, pc, pRead, _, hat, hc, hv, ham, hres, hserver, hwin, hspan, hπ, hsound⟩

theorem PouwWorkRun : Guarantees.PouwWorkRun := by
  intro L E α₀ _ Q R S _ _ _ _ CM hnn prot D g δ hg hG U hU w κ hκ hw t εs hεs _ I F i j verdict amount q hq h
  exact ComputeWorkRun I F i j verdict amount _ (computeAudited_of_pearlC hnn hg hG hU hκ hw hεs hq h)

end Slowdown.SecurityProofs
