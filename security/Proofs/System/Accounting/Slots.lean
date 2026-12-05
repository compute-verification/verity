module

public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Proofs.Model.Argument
public import Proofs.Core.Game.Prob
public import Proofs.ResourceAccounting.Actual.Outside
public import Proofs.ResourceAccounting.Actual.Device
public import Proofs.Pouw.PerRunStop
public import Proofs.Poub.BandwidthAudit
public import Proofs.Pous.Period
import Proofs.Pouw.PerRunJoint
import Proofs.Pouw.PerRunPriced
import Proofs.Pouw.Prob
public import Proofs.Core.Game.Flip

/-!
# Each audit's guarantee is soundness for its amount

Each audit's per-run guarantee is soundness for its amount (`Verity.Sound`), at the run of the audits' coins, one
uniform coin (`Game.draw`). At each coin the computation is a run of the actual-circuit model, its declared
circuit's gates those charged to an account of the audit's, and the joint audit's schedule is the one the run
induces on the device (`Actual.Run.schedule`). Each statement is a slot, what one audit's guarantee gives of the
machines' gates, and holds at any frame, at a window that is the audit's window on the audit's device.

* `work_slot`: the compute audit's guarantee on the priced sum at certificate `W` is soundness for `WorkAtLeast` at
  `⌈W − pRead · read⌉`, `read` the bits the compute account read from device memory on that run; `w1_slot` is
  Pearl-C's audit at W1 priced, from the gap property per coin (`w1Stop_computeSoundPerRunPriced`).
* `held_slot`: the capacity audit's guarantee at certificate `S` over one tick is soundness for `HeldAtLeast` at
  `⌈S⌉`, at a window whose cut is the end of that tick: the schedule charges the capacity account what the device
  holds there (`mem_le_state`). `pous_slot` is PoUS's period, from `periodCapacity`.
* `delivered_slot`: the bandwidth audit's guarantee at certificate `Q` is soundness for `DeliveredAtLeast` at `⌈Q⌉`,
  on the chip alone, whose memory link ends at a leaf of the chip with its other end outside it. It is the one slot
  that reads a hardware model, and of it only where each link ends (`Placed.Links`' first half): every run's wires
  run on links between their gates' leaves. `poub_slot` is PoUB's audit, from `BandwidthOfAuditPerRun`.

`work_le_window` and `held_le_state` take the schedule's charges to the run: the compute account's work over its
window is work its gates do on the device, and the capacity account's charge over one tick is held on the device at
the end of it.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset Slowdown.Security

open scoped ENNReal

section Audit

variable {L : Type*} {ι α E ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] {d : Device ι} (r : Run d α ΩW ΩQ ΩS)
  (ρ : ΩW × ΩQ × ΩS → Actual.Run L) (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
  (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true) (acct : ∀ ω, Fin (ρ ω).A.N → α)

/-- **The computation at the coins `ω`**: the run `ρ ω` with its usage and registered inputs, its declared circuit's
gates those charged to the account of the resource `res`. -/
abbrev computation (res : Resource) (ω : ΩW × ΩQ × ΩS) : Computation L E :=
  ⟨ρ ω, usage ω, θ ω, hθ ω, univ.filter fun g => acct ω g = r.acct res⟩

variable [DecidableEq L] (chip mem : Finset L) (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass) (hbm : E × L)
  (side : ι → E × L)

/-- The work the compute audit charges its account over its window `[a, a + n)` is work the account's gates do on the
device in those ticks, at a pricing that is the audit's price on each op class. -/
theorem work_le_window {a n : ℕ} (hwin : r.win .compute = ⟨a, n⟩) (ω : ΩW × ΩQ × ΩS)
    (hsched : r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) (pc : Price)
    (hπ : ∀ g, (ρ ω).A.x g ∈ chip ∪ mem → (usage ω).π g = (cls ω g).elim 0 pc) :
    r.work pc ω ≤ (ρ ω).A.work (usage ω).π ((ρ ω).A.region (chip ∪ mem) (Set.Ico a (a + n)) ∩
      univ.filter fun g => acct ω g = r.acct .compute) := by
  have hwork := covers_work (ρ ω) chip mem (cls ω) (acct ω) (usage ω).link hbm side
    (fun g hg => hπ g (by convert hg)) ⟨a, n⟩ (r.acct .compute)
  rw [Run.work, hsched, hwin, ← hwork]
  refine sum_le_sum_of_subset fun g hg => ?_
  obtain ⟨hg, ha⟩ := mem_filter.1 hg
  exact mem_inter.2 ⟨by convert hg, mem_filter.2 ⟨mem_univ _, ha⟩⟩

/-- What the capacity audit charges its account over the one tick `c` is held on the device at the end of that tick
(`mem_le_state`). -/
theorem held_le_state {c : ℕ} (hwin : r.win .capacity = ⟨c, 1⟩) (ω : ΩW × ΩQ × ΩS)
    (hsched : r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) :
    r.held ω ≤ (ρ ω).A.width ((ρ ω).state (chip ∪ mem) (c + 1) ∩
      univ.filter fun g => acct ω g = r.acct .capacity) := by
  rw [Run.held, hsched, hwin, Schedule.held]
  change ∑ τ ∈ Finset.Ico c (c + 1), _ ≤ _
  rw [Nat.Ico_succ_singleton, sum_singleton]
  convert mem_le_state (ρ ω) chip mem (cls ω) (acct ω) (usage ω).link hbm side c (r.acct .capacity)

section Slots

open scoped ENNReal

variable [Fintype ΩW] [Fintype ΩQ] [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩQ] [Nonempty ΩS] (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **Work's slot, filled by the compute audit.** The window is the compute audit's window `[a, a + n)` on the
device `chip ∪ mem`, the declared circuit's gates are those of an account `res` the compute audit charges, and the
pricing is the compute audit's price `pc` on each op class and nothing on a gate of none. Where the compute audit has
its per-run guarantee on the priced sum at certificate `W`, read price `pRead` and error `ε`, it is sound for
`WorkAtLeast` at `⌈W − pRead · read⌉` with error `ε`, `read` the bits the compute account read from device memory on
that run. -/
theorem work_slot (res : Resource) (hres : r.acct res = r.acct .compute) (hserver : F.server i = chip ∪ mem)
    {a n : ℕ} (hwin : r.win .compute = ⟨a, n⟩) (hspan : F.span j = Set.Ico a (a + n))
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) (pc : Price)
    (hπ : ∀ ω g, (ρ ω).A.x g ∈ chip ∪ mem → (usage ω).π g = (cls ω g).elim 0 pc) {pRead W ε : ℝ}
    (hsound : r.ComputeSoundPerRunPriced pc pRead W ε) :
    Sound (Game.draw (ΩW × ΩQ × ΩS)) (r.accepts .compute)
      (fun ω => computation r ρ usage θ hθ acct res ω ∈ WorkAtLeast F i j ⌈W - pRead * r.pouwRead ω⌉₊)
      (ENNReal.ofReal ε) := by
  refine sound_flip_of_pr ((Pouw.pr_mono fun ω hω => ⟨hω.1, lt_of_not_ge fun hge => hω.2 ?_⟩).trans
    (r.pr_computePricedLt_le hsound))
  have hx : ⌈W - pRead * r.pouwRead ω⌉₊ ≤ r.work pc ω := Nat.ceil_le.2 (by linarith)
  refine hx.trans ((work_le_window r ρ usage acct chip mem cls hbm side hwin ω (hsched ω) pc (hπ ω)).trans
    (le_of_eq ?_))
  change _ = (ρ ω).A.work (usage ω).π ((ρ ω).A.region (F.server i) (F.span j) ∩
    univ.filter fun g => acct ω g = r.acct res)
  rw [hserver, hspan, hres]

/-- **Memory's slot, filled by the capacity audit.** The capacity audit's window is the one tick `c`, the window's
cut is the end of that tick on the device `chip ∪ mem`, and the declared circuit's gates are those of an account
`res` the capacity audit charges. Where the capacity audit has its per-run guarantee at certificate `S` and error
`ε`, it is sound for `HeldAtLeast` at `⌈S⌉` with error `ε`. -/
theorem held_slot (res : Resource) (hres : r.acct res = r.acct .capacity) (hserver : F.server i = chip ∪ mem)
    {c : ℕ} (hwin : r.win .capacity = ⟨c, 1⟩) (hcut : F.cuts.τ j.castSucc = c + 1)
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) {S ε : ℝ}
    (hsound : r.CapacitySoundPerRun S ε) :
    Sound (Game.draw (ΩW × ΩQ × ΩS)) (r.accepts .capacity)
      (fun ω => computation r ρ usage θ hθ acct res ω ∈ HeldAtLeast F i j ⌈S⌉₊) (ENNReal.ofReal ε) := by
  refine sound_flip_of_pr ((Pouw.pr_mono fun ω hω => ⟨hω.1, lt_of_not_ge fun hge => hω.2 ?_⟩).trans
    (r.pr_capacityLt_le hsound))
  have hx : ⌈S⌉₊ ≤ r.held ω := Nat.ceil_le.2 (by
    rw [hwin] at hge
    simpa using hge)
  refine hx.trans ((held_le_state r ρ usage acct chip mem cls hbm side hwin ω (hsched ω)).trans (le_of_eq ?_))
  change _ = (ρ ω).A.width ((ρ ω).state (F.server i) (F.cuts.τ j.castSucc) ∩
    univ.filter fun g => acct ω g = r.acct res)
  rw [hserver, hcut, hres]

/-- **Bandwidth's slot, filled by the bandwidth audit.** The window is the bandwidth audit's window `[a, a + n)` on
the chip, the memory link `hbm` ends at a leaf of `chip` and its other end is outside `chip`, every run is within
the hardware's links, and the declared circuit's gates are those charged to the bandwidth account. Where the
bandwidth audit has its per-run guarantee at certificate `Q` and error `ε`, it is sound for `DeliveredAtLeast` at
`⌈Q⌉` with error `ε`. -/
theorem delivered_slot (hw : Hardware L E) (hserver : F.server i = chip) {a n : ℕ}
    (hwin : r.win .bandwidth = ⟨a, n⟩) (hlo : F.cuts.τ j.castSucc = a) (hhi : F.cuts.τ j.succ = a + n)
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side)
    (hchip : hbm.2 ∈ chip)
    (hfar : ∀ y, hw.ends hbm.1 = (y, hbm.2) ∨ hw.ends hbm.1 = (hbm.2, y) → y ∉ chip)
    (hH : ∀ ω, computation r ρ usage θ hθ acct .bandwidth ω ∈ DeliveredWithin hw) {Q ε : ℝ}
    (hsound : r.BandwidthSoundPerRun Q ε) :
    Sound (Game.draw (ΩW × ΩQ × ΩS)) (r.accepts .bandwidth)
      (fun ω => computation r ρ usage θ hθ acct .bandwidth ω ∈ DeliveredAtLeast F i j ⌈Q⌉₊)
      (ENNReal.ofReal ε) := by
  refine sound_flip_of_pr ((Pouw.pr_mono fun ω hω => ⟨hω.1, lt_of_not_ge fun hge => hω.2 ?_⟩).trans
    (r.pr_bandwidthLt_le hsound))
  have hx : ⌈Q⌉₊ ≤ r.read ω := Nat.ceil_le.2 hge
  refine hx.trans ?_
  change _ ≤ (computation r ρ usage θ hθ acct .bandwidth ω).delivered F i j _
  unfold Computation.delivered
  rw [hserver, hlo, hhi, Run.read, hsched, hwin]
  refine sum_le_sum fun τ _ => ?_
  have h := read_le_delivered (ρ ω) chip mem (cls ω) (acct ω) (usage ω).link hbm side hchip
    (fun g s hs hne hl hy => hfar _ (by
      have he := ((hH ω).1 g s hs hne).2
      rwa [hl, hy] at he)) τ (r.acct .bandwidth)
  convert h

end Slots

end Audit

section Compute

variable {L : Type*} {E : Type} [DecidableEq L] (chip mem : Finset L)

variable {ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [Fintype ΩW] [Fintype ΩQ] [Fintype ΩS] [Nonempty ΩQ]
  [Nonempty ΩS] {d : Device ι} (r : Run d α ΩW ΩQ ΩS) (ρ : ΩW × ΩQ × ΩS → Actual.Run L)
  (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
  (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true)
  (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass) (acct : ∀ ω, Fin (ρ ω).A.N → α)

/-- **Work's slot at Pearl-C's audit, W1 priced**: `work_slot` with the compute audit's guarantee from the gap
property per coin over `w1Priced`, for a run that realizes `W1.w1Stop`. The certificate is
`(1 − g) (1 − ε_s) ∑ W_ref` and the error `(1 − ε_s)^k + δ` at the device's oracle queries over the window, `k` the
tickets. -/
theorem w1_slot {Q O S : Type} [Fintype Q] [DecidableEq Q] [Fintype O] [Fintype S] (dv : Pouw.PearlC.W1.W1Device)
    (hdv : Pouw.PearlC.W1BudgetAbort.Positive dv) (salt : S → List ℕ) {P : Pouw.PearlC.Protocol Q O S}
    {D : Pouw.PearlC.Layout → Prop} {g : ℝ} {δ : ℕ → ℕ → ℝ} (hg : g < 1)
    (hG : Pouw.PearlC.GGapPerCoin (Pouw.PearlC.W1.w1Priced dv salt) P D g δ) {U : Pouw.PearlC.Workload}
    (hU : U.InDomain P D) {w : ℕ → ℕ} {κ : ℝ} (hκ : 0 ≤ κ) (hw' : ∀ u < U.layout.N, P.Wref U.layout u = κ * w u)
    {k : ℕ} {εs : ℝ} (hεs : εs ≤ 1) [Nonempty (PearlCCoins Q O S U w k)]
    (r : Run d α (PearlCCoins Q O S U w k) ΩQ ΩS) (ρ : PearlCCoins Q O S U w k × ΩQ × ΩS → Actual.Run L)
    (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
    (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true) (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass)
    (acct : ∀ ω, Fin (ρ ω).A.N → α) (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (res : Resource)
    (hres : r.acct res = r.acct .compute) (hserver : F.server i = chip ∪ mem) {a n : ℕ}
    (hwin : r.win .compute = ⟨a, n⟩) (hspan : F.span j = Set.Ico a (a + n)) (hbm : E × L) (side : ι → E × L)
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) (pc : Price)
    (hπ : ∀ ω g, (ρ ω).A.x g ∈ chip ∪ mem → (usage ω).π g = (cls ω g).elim 0 pc) {pRead : ℝ}
    (hq : d.rate .oracle * (r.win .compute).len ≤ 2 ^ 64)
    (real : RealizesPearlCPriced (Pouw.PearlC.W1.w1Stop dv salt) P U w r pc pRead) :
    Sound (Game.draw (PearlCCoins Q O S U w k × ΩQ × ΩS)) (r.accepts .compute)
      (fun ω => computation r ρ usage θ hθ acct res ω ∈ WorkAtLeast F i j
        ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range U.layout.N, P.Wref U.layout u - pRead * r.pouwRead ω⌉₊)
      (ENNReal.ofReal ((1 - εs) ^ k + δ (d.rate .oracle * (r.win .compute).len) U.layout.N)) :=
  work_slot r ρ usage θ hθ acct chip mem cls hbm side F i j res hres hserver hwin hspan hsched pc hπ
    (w1Stop_computeSoundPerRunPriced dv hdv salt hg hG hU hκ hw' hεs r hq real)

end Compute

section Bandwidth

variable {L : Type*} {E : Type} [DecidableEq L] (hw : Hardware L E) (chip mem : Finset L)

variable {ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [Fintype ΩW] [Fintype ΩQ] [Fintype ΩS] [Nonempty ΩW]
  [Nonempty ΩS] {d : Device ι} (r : Run d α ΩW ΩQ ΩS) (ρ : ΩW × ΩQ × ΩS → Actual.Run L)
  (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
  (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true)
  (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass) (acct : ∀ ω, Fin (ρ ω).A.N → α)

/-- **Bandwidth's slot at PoUB's audit**: `delivered_slot` at the bandwidth audit's game with a store of `N` blocks
of `b` bits, `h`-bit tags, `s` sampled blocks and at most `G` regenerations (`RealizesBandwidth`), at the certificate
and the error of `BandwidthOfAuditPerRun`. -/
theorem poub_slot [Fintype ι] {N b h s G : ℕ} (k lam : ℕ) [Nonempty (BandwidthCoins N b h s)]
    (r : Run d α ΩW (BandwidthCoins N b h s) ΩS)
    (ρ : ΩW × BandwidthCoins N b h s × ΩS → Actual.Run L) (usage : ∀ ω, Usage (ρ ω).A E)
    (θ : ∀ ω, Finset (Fin (ρ ω).A.N)) (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true)
    (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass) (acct : ∀ ω, Fin (ρ ω).A.N → α) (F : Frame L) (i : Fin F.n)
    (j : Fin F.cuts.J) (hserver : F.server i = chip) {a n : ℕ} (hwin : r.win .bandwidth = ⟨a, n⟩)
    (hlo : F.cuts.τ j.castSucc = a) (hhi : F.cuts.τ j.succ = a + n) (hbm : E × L) (side : ι → E × L)
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side)
    (hchip : hbm.2 ∈ chip)
    (hfar : ∀ y, hw.ends hbm.1 = (y, hbm.2) ∨ hw.ends hbm.1 = (hbm.2, y) → y ∉ chip)
    (hH : ∀ ω, computation r ρ usage θ hθ acct .bandwidth ω ∈ DeliveredWithin hw) (hN : 0 < N)
    (real : RealizesBandwidth G r) :
    Sound (Game.draw (ΩW × BandwidthCoins N b h s × ΩS)) (r.accepts .bandwidth)
      (fun ω => computation r ρ usage θ hθ acct .bandwidth ω ∈ DeliveredAtLeast F i j
        ⌈((k * b : ℕ) : ℝ) - d.chip - ((∑ i, d.cap i * (r.win .bandwidth).len : ℕ) : ℝ) - ((G * b : ℕ) : ℝ) - lam⌉₊)
      (ENNReal.ofReal ((((k - 1 : ℕ) : ℝ) / N) ^ s + (s : ℝ) / 2 ^ h +
        (((d.rate .oracle * (r.win .bandwidth).len).choose k : ℕ) : ℝ) / 2 ^ lam)) :=
  delivered_slot r ρ usage θ hθ acct chip mem cls hbm side F i j hw hserver hwin hlo hhi hsched hchip hfar hH
    (ResourceAccounting.SecurityProofs.BandwidthOfAuditPerRun N b h s G k lam ι α ΩW ΩS d r hN real)

end Bandwidth

section Capacity

variable {L : Type*} {E : Type} [DecidableEq L] (chip mem : Finset L) (c : ℕ)

variable {ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [Fintype ΩW] [Fintype ΩQ] [Fintype ΩS] [Nonempty ΩW]
  [Nonempty ΩQ] {d : Device ι} (r : Run d α ΩW ΩQ ΩS) (ρ : ΩW × ΩQ × ΩS → Actual.Run L)
  (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
  (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true)
  (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass) (acct : ∀ ω, Fin (ρ ω).A.N → α)

open Pous Pous.EndToEnd PousVerifier PousVerifier.Properties Pous.Period in
set_option exponentiation.threshold 20000 in
/-- **Memory's slot at PoUS's period**: `held_slot` at PoUS's per-period guarantee
(`Pous.Period.SecurityProofs.periodCapacity`), under P2's security in the ring model at `(D, K, R)`, for a prover
strategy under the device model whose session is the tick `c`, a capacity verdict that is the verifier's whole
decision outside a break, any certificate `S` that with the chip's state and what the links carry in a round is at
most `S₀`, and the error `δ + ε_max`. -/
theorem pous_slot [Fintype ι] {D K R : ℕ} (hP : Pous.P2.Assumptions.P2RingAuditSecure D K R)
    [Nonempty ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)]
    (r : Run d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
    (ρ : ΩW × ΩQ × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) → Actual.Run L)
    (usage : ∀ ω, Usage (ρ ω).A E) (θ : ∀ ω, Finset (Fin (ρ ω).A.N))
    (hθ : ∀ ω, ∀ a ∈ θ ω, (ρ ω).A.isInput a = true) (cls : ∀ ω, Fin (ρ ω).A.N → Option OpClass)
    (acct : ∀ ω, Fin (ρ ω).A.N → α) (P : Audits ΩW ΩQ) (τ : Strategy ΩW ΩQ) (round : ℕ) (S : ℝ)
    (hdev : DeviceModel r P τ D K R round) (hinst : Instantiates P τ)
    (hS : S + d.chip + ((∑ i, d.cap i * round : ℕ) : ℝ) ≤ Pous.EndToEnd.S)
    (hv : ∀ ω, r.accepts .capacity ω → P.Accepts ω ∧ ¬ P.Break ω) (F : Frame L) (i : Fin F.n)
    (j : Fin F.cuts.J) (res : Resource) (hres : r.acct res = r.acct .capacity)
    (hserver : F.server i = chip ∪ mem) (hwin : r.win .capacity = ⟨c, 1⟩)
    (hcut : F.cuts.τ j.castSucc = c + 1) (hbm : E × L) (side : ι → E × L)
    (hsched : ∀ ω, r.schedule ω = (ρ ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side) :
    Sound (Game.draw (ΩW × ΩQ × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)))
      (r.accepts .capacity) (fun ω => computation r ρ usage θ hθ acct res ω ∈ HeldAtLeast F i j ⌈S⌉₊)
      (ENNReal.ofReal ((Params.δ : ℝ) + Params.εMax.toReal)) :=
  held_slot r ρ usage θ hθ acct chip mem cls hbm side F i j res hres hserver hwin hcut hsched
    (Pous.Period.SecurityProofs.periodCapacity D K R hP ι α ΩW ΩQ d r P τ round S hdev hinst (by
      rw [hwin]
      simpa using hS) hv).1

end Capacity

end Slowdown.SecurityProofs
