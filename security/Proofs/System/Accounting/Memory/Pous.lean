module

public import Definitions.System.Accounting.Memory.Pous
public import Properties.System.Accounting.Memory.Pous
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Audit

/-!
# PoUS enforces the bits held: the proofs

`MemoryHeld` is `held_slot` at an audited run. `MemoryHeldRun` is it at each program's audited run (`AuditOver`),
and `MemoryRegisteredRun` the same where the capacity account's gates are registered inputs: the bits of them held
are among the registered inputs held.

At PoUS's deployed check the per-run guarantee is PoUS's own: a joint run whose capacity audit is PoUS's period has
it (`Pous.Period.Realizes.capacitySound`, from `periodCapacity`), so a run that is PoUS's audit of the machines is
audited for capacity (`capacityAudited_of_pous`, `registeredAudited_of_pous`), and `PousHeldRun` and
`PousRegisteredRun` are `MemoryHeldRun` and `MemoryRegisteredRun` there. At the run of an audited run's coins the
tie is the audited run's own facts and the realization (`pousRegisteredAudited_coins`).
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

set_option exponentiation.threshold 20000

open Pous Pous.EndToEnd PousVerifier PousVerifier.Properties

instance pousCoins_nonempty : Nonempty ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) :=
  ⟨(Classical.choice (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).nonemptyΩ, default, default)⟩

/-- A joint run whose capacity audit is PoUS's period has the capacity audit's per-run guarantee at PoUS's error,
under P2's security in the ring model (`periodCapacity`). -/
theorem _root_.Pous.Period.Realizes.capacitySound {ι α ΩW ΩQ : Type} [Fintype ι] [Fintype α] [Fintype ΩW]
    [Fintype ΩQ] {d : Device ι} {D K R : ℕ} {S : ℝ}
    {r : Run d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)}
    (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R) (h : Pous.Period.Realizes D K R S r) :
    r.CapacitySoundPerRun S ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal) := by
  obtain ⟨P, τ, round, hdev, hinst, hfit, hv⟩ := h
  exact (Pous.Period.SecurityProofs.periodCapacity D K R hP ι α ΩW ΩQ d r P τ round S hdev hinst hfit hv).1

universe v

variable {L : Type*} {E α₀ : Type} [DecidableEq L] {I : Interaction.{_, v} α₀ (Computation L E)} {F : Frame L}
  {i : Fin F.n} {j : Fin F.cuts.J} {D K R : ℕ} {verdict : α₀ → Prop} {amount : α₀ → ℕ}

/-- A run that is PoUS's audit of the machines at a window is audited for capacity there, at PoUS's error. -/
theorem capacityAudited_of_pous (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R)
    (h : PousAudited I F i j D K R verdict amount) :
    CapacityAudited I F i j verdict amount ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal) := by
  intro P
  obtain ⟨ι, α, ΩW, ΩQ, iι, iα, iα', iW, iQ, nW, nQ, d, au, out, res, c, S, hat, hc, hv, ham, hres, hserver, hwin,
    hcut, hreal⟩ := h P
  exact ⟨ι, α, ΩW, ΩQ, _, iα, iα', iW, iQ, inferInstance, nW, nQ, inferInstance, d, au, out, res, c, S, hat, hc, hv,
    ham, hres, hserver, hwin, hcut, Pous.Period.Realizes.capacitySound hP hreal⟩

/-- A run whose registered inputs are PoUS's audit of the machines at a window has them audited for capacity there,
at PoUS's error. -/
theorem registeredAudited_of_pous (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R)
    (h : PousRegisteredAudited I F i j D K R verdict amount) :
    RegisteredAudited I F i j verdict amount ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal) := by
  intro P
  obtain ⟨ι, α, ΩW, ΩQ, iι, iα, iα', iW, iQ, nW, nQ, d, au, out, res, c, S, hat, hc, hv, ham, hreg, hserver, hwin,
    hcut, hreal⟩ := h P
  exact ⟨ι, α, ΩW, ΩQ, _, iα, iα', iW, iQ, inferInstance, nW, nQ, inferInstance, d, au, out, res, c, S, hat, hc, hv,
    ham, hreg, hserver, hwin, hcut, Pous.Period.Realizes.capacitySound hP hreal⟩

/-- An audited run whose capacity audit is PoUS's period, the gates its capacity account is charged registered
inputs, is PoUS's audit of the machines at the run of its coins, its verdict the capacity audit's and its amount the
certificate's. -/
theorem pousRegisteredAudited_coins {ι α ΩW ΩQ : Type} [Fintype ι] [Fintype α] [DecidableEq α] [Fintype ΩW]
    [Fintype ΩQ] [Nonempty ΩW] [Nonempty ΩQ] {d : Device ι}
    (au : Audited L E d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (res : Resource) (c : ℕ) {S : ℝ}
    (hreg : ∀ ω g, au.acct ω g = au.audit.acct .capacity → g ∈ au.registered ω)
    (hserver : F.server i = au.chip ∪ au.mem) (hwin : au.audit.win .capacity = ⟨c, 1⟩)
    (hcut : F.cuts.τ j.castSucc = c + 1) (hreal : Pous.Period.Realizes D K R S au.audit) :
    PousRegisteredAudited (au.interaction res) F i j D K R (au.audit.accepts .capacity) (fun _ => ⌈S⌉₊) := by
  intro P
  refine ⟨ι, α, ΩW, ΩQ, inferInstance, inferInstance, inferInstance, inferInstance, inferInstance, inferInstance,
    inferInstance, d, au, id, res, c, S, fun Ev => ?_, fun _ => rfl, fun _ h => h, fun _ => le_rfl, hreg, hserver,
    hwin, hcut, hreal⟩
  rfl

theorem PousHeldRun : Guarantees.PousHeldRun := fun I F i j _ _ _ verdict amount hP h =>
  MemoryHeldRun I F i j verdict amount _ (capacityAudited_of_pous hP h)

theorem PousRegisteredRun : Guarantees.PousRegisteredRun := fun I F i j _ _ _ verdict amount hP h =>
  MemoryRegisteredRun I F i j verdict amount _ (registeredAudited_of_pous hP h)

end Slowdown.SecurityProofs
