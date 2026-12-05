module

public import Definitions.System.Accounting.Memory.Pous
public import Properties.System.Accounting.Memory.Pous
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Audit
public import Proofs.Pous.Pooled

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

`PousPooledRun` is PoUS's pooled statement (`pooledShort_log`) at each value of the coins that are not a session's
capacity coins: outside its event fewer than `M` sessions are accepted short, and a session accepted with no break
that is not short held the certificate over its tick, so its window's server holds it at the cut
(`registeredHeld_of_held`).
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

/-- Where an audited run's capacity account held at least `S` bit-ticks over its one tick, the gates it is charged
registered inputs, the server holds at least `⌈S⌉` bits of the registered inputs at the cut after the tick. -/
theorem registeredHeld_of_held {ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] {d : Device ι}
    (au : Audited L E d α ΩW ΩQ ΩS) (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) {c : ℕ} {S : ℝ}
    (hreg : ∀ ω g, au.acct ω g = au.audit.acct .capacity → g ∈ au.registered ω)
    (hserver : F.server i = au.chip ∪ au.mem) (hwin : au.audit.win .capacity = ⟨c, 1⟩)
    (hcut : F.cuts.τ j.castSucc = c + 1) (ω : ΩW × ΩQ × ΩS)
    (hS : S * (au.audit.win .capacity).len ≤ au.audit.held ω) :
    au.computation .capacity ω ∈ RegisteredHeldAtLeast F i j ⌈S⌉₊ := by
  have hx : ⌈S⌉₊ ≤ au.audit.held ω := Nat.ceil_le.2 (by
    rw [hwin] at hS
    simpa using hS)
  refine hx.trans ((held_le_state au.audit au.run au.usage au.acct au.chip au.mem au.cls au.hbm au.side hwin ω
    (au.induced ω)).trans ?_)
  change _ ≤ (au.run ω).A.width ((au.run ω).state (F.server i) (F.cuts.τ j.castSucc) ∩ au.registered ω)
  rw [hserver, hcut]
  exact ResourceAccounting.SecurityProofs.Actual.width_mono (au.run ω).A
    (Finset.inter_subset_inter_left fun g hg => hreg ω g (Finset.mem_filter.1 hg).2)

open Pous.Period Finset in
/-- **PoUS over a period enforces the registered inputs held at all but a few windows.** Under P2's security in
the ring model at `(D, K, R)`, where the run is PoUS's audits of the machines over a period of `U` sessions
(`PousPooledAudited`) and `M` meets the count at `δ'` (`Pous.Period.CountMeets`), the audits enforce, with the one
error `δ'` for the period, that at each window but those no session audits and `M − 1` more the server holds at
least `⌈S⌉` bits of the registered inputs at the cut that opens it (`RegisteredHeldAtLeastBut`). -/
theorem PousPooledRun (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L) (D K R U M : ℕ)
    (w : Fin U → Fin F.n × Fin F.cuts.J) (S δ' z : ℝ) (verdict : α₀ → Prop)
    (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R) (hz : 1 < z) (hδ' : 0 < δ')
    (hcount : Pous.Period.CountMeets U M δ' z) (h : PousPooledAudited I F D K R U w S verdict) :
    (⟨verdict, fun _ => RegisteredHeldAtLeastBut F ⌈S⌉₊ ((Finset.univ \ Finset.univ.image w).card + (M - 1)),
      ENNReal.ofReal δ'⟩ : Narrowing α₀ (Computation L E)).Enforces I := by
  classical
  intro P
  obtain ⟨ι, α, Ω₀, ΩW, ΩQ, iι, iα, iα', iΩ, nΩ, d, au, aud, o, τ, round, out, hat, hfix, hall⟩ := h P
  refine (hat _).trans_le (sound_flip_of_pr (acc := fun ω => verdict (out ω))
    (E := fun ω => I.circuit P (out ω) ∈
      RegisteredHeldAtLeastBut F ⌈S⌉₊ ((univ \ univ.image w).card + (M - 1)))
    (Pouw.pr_prod_le _ δ' hδ'.le fun ω₀ => ?_))
  refine (Pouw.pr_mono fun x hx => ?_).trans (Pous.Period.SecurityProofs.pooledShort_log D K R hP U ι α ΩW ΩQ d
    (fun u x => (au ω₀ u x).audit) (aud ω₀) (o ω₀) (τ ω₀) round S (hfix ω₀) (fun u x => (hall ω₀ u x).2.2.1)
    (fun u x => (hall ω₀ u x).2.2.2.1) (fun u x => (hall ω₀ u x).2.2.2.2.1) δ' z M hz hδ' hcount)
  by_contra hlt
  refine hx.2 (?_ : ∃ bad : Finset (Fin F.n × Fin F.cuts.J), bad.card ≤ _ ∧
    ∀ i j, (i, j) ∉ bad → I.circuit P (out (ω₀, x)) ∈ RegisteredHeldAtLeast F i j ⌈S⌉₊)
  refine ⟨(univ \ univ.image w) ∪ (univ.filter fun u =>
    ShortAccepted (fun u x => (au ω₀ u x).audit) (aud ω₀) (o ω₀) S u x).image w,
    (card_union_le _ _).trans (Nat.add_le_add_left (card_image_le.trans
      (Nat.le_sub_one_of_lt (not_le.1 hlt))) _), fun i j hij => ?_⟩
  rw [mem_union, not_or] at hij
  obtain ⟨u, -, hu⟩ := mem_image.1 (by simpa using hij.1 : (i, j) ∈ univ.image w)
  obtain ⟨hc, hv, -, -, -, hreg, hserver, c, hwin, hcut⟩ := hall ω₀ u x
  have hacc := hv hx.1
  have hheld : S * ((au ω₀ u x).audit.win .capacity).len ≤
      ((au ω₀ u x).audit.held ((o ω₀ u x).1, (o ω₀ u x).2, x u) : ℝ) :=
    not_lt.1 fun hshort => hij.2 (mem_image.2 ⟨u, mem_filter.2 ⟨mem_univ u, hacc.1, hacc.2, hshort⟩, hu⟩)
  have hreg' := registeredHeld_of_held (au ω₀ u x) F (w u).1 (w u).2 hreg hserver hwin hcut _ hheld
  rw [hu] at hreg'
  rw [hc]
  exact hreg'

/-- **PoUS enforces the bits held, over a run.** Under P2's security in the ring model at `(D, K, R)`
(`P2RingAuditSecure`), where the run is PoUS's audit of the machines at window `(i, j)` (`PousAudited`), the audit
enforces `HeldAtLeast` at the amount the verifier reads, with PoUS's error `δ + ε_max`, in the run. -/
theorem PousHeldRun (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (D K R : ℕ) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R)
    (h : PousAudited I F i j D K R verdict amount) :
    (⟨verdict, fun a => HeldAtLeast F i j (amount a),
      ENNReal.ofReal ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal)⟩ : Narrowing α₀ (Computation L E)).Enforces I :=
  MemoryHeldRun I F i j verdict amount _ (capacityAudited_of_pous hP h)

/-- **PoUS enforces the registered inputs held, over a run.** Under P2's security in the ring model at `(D, K, R)`,
where the run's registered inputs are PoUS's audit of the machines at window `(i, j)` (`PousRegisteredAudited`),
the audit enforces `RegisteredHeldAtLeast` at the amount the verifier reads, with PoUS's error `δ + ε_max`, in the
run. -/
theorem PousRegisteredRun (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L) (i : Fin F.n)
    (j : Fin F.cuts.J) (D K R : ℕ) (verdict : α₀ → Prop) (amount : α₀ → ℕ)
    (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R) (h : PousRegisteredAudited I F i j D K R verdict amount) :
    (registeredHeld F i j verdict amount
      (ENNReal.ofReal ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal))).Enforces I :=
  MemoryRegisteredRun I F i j verdict amount _ (registeredAudited_of_pous hP h)

end Slowdown.SecurityProofs
