module

public import Definitions.System.Accounting.Audit
public import Definitions.Model.Amounts
public import Definitions.Pouw.PerRun
public import Definitions.Assumptions.Pouw
public import Definitions.Pouw.PearlC.W1Stop

/-!
# PoUW: the work the declared circuit does (trusted)

The compute audit (PoUW) establishes work's amount. At a window that is its own on its own device, where it accepts
at certificate `W`, the declared circuit's gates do at least `⌈W − pRead · read⌉` work, `read` the bits the compute
account read from device memory on that run (`Audited.work`).

* `ComputeWork`: the audit enforces that with the error of its per-run guarantee on the priced sum
  (`ResourceAccounting.Run.ComputeSoundPerRunPriced`), whatever audit has that guarantee.
* `ComputeWorkRun`: the same over a run with messages (`Verity.Interaction`), the audit a verdict and an amount read
  off the verifier's output, where the run against each program is an audited run with that guarantee
  (`ComputeAudited`, `AuditOver`).
* `PouwWorkRun`: Pearl-C's audit does over a run, from the gap property per coin (`Pouw.PearlC.GGapPerCoin`), at the
  certificate `(1 − g) (1 − ε_s) ∑ W_ref` and the error `(1 − ε_s)^t + δ(q, N)`, `t` the tickets and `q` the
  device's oracle queries over the window. Its premise on the run holds no guarantee of the audit's
  (`PearlCAudited`): the run against each program is an audited run whose compute audit is Pearl-C's audit of a
  program of Pearl-C's machine, at a cost the machines' gates cover.
-/

@[expose] public section

namespace Slowdown.Security.Audited

open Verity ResourceAccounting Finset

variable {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] {d : Device ι}
  (au : Audited L E d α ΩW ΩQ ΩS)

/-- **The compute audit at window `(i, j)`**, at certificate `W`, read price `pRead` and error `ε`: at the coins `ω`
the declared circuit's gates do at least `⌈W − pRead · read⌉` work in the window, `read` the bits the compute
account read from device memory at `ω`. -/
def work (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (pRead W ε : ℝ) :
    Narrowing (ΩW × ΩQ × ΩS) (Computation L E) :=
  au.narrowing .compute (fun ω => WorkAtLeast F i j ⌈W - pRead * au.audit.pouwRead ω⌉₊) ε

end Slowdown.Security.Audited

namespace Slowdown.Security

open Verity ResourceAccounting

universe v

/-- **The run is audited for work at window `(i, j)`.** For every program `P` the run against it is an audited run
`au` (its coins the run's, its computation `P`'s circuit), with `ComputeWork`'s premises on it and the compute
audit's per-run guarantee at certificate `W`, read price `pRead` and error `ε`, which accepts wherever the
verifier's verdict does and whose amount `⌈W − pRead · read⌉` is at least the amount the verifier reads. -/
def ComputeAudited {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E))
    (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Fintype ΩS) (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ΩS) (out : ΩW × ΩQ × ΩS → α₀) (res : Resource) (a n : ℕ) (pc : Price)
      (pRead W : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .compute ω) ∧
      (∀ ω, amount (out ω) ≤ ⌈W - pRead * au.audit.pouwRead ω⌉₊) ∧
      au.audit.acct res = au.audit.acct .compute ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .compute = ⟨a, n⟩ ∧ F.span j = Set.Ico a (a + n) ∧
      (∀ ω g, (au.run ω).A.x g ∈ au.chip ∪ au.mem → (au.usage ω).π g = (au.cls ω g).elim 0 pc) ∧
      au.audit.ComputeSoundPerRunPriced pc pRead W ε

/-- **The run is Pearl-C's audit of the machines at window `(i, j)`.** For every program `P` the run against it is
an audited run `au` whose compute coins are Pearl-C's, the oracle, the salt and `t` tickets weighted by `w` (its
coins the run's, its computation `P`'s circuit), with `ComputeWork`'s premises on it. Its compute audit is Pearl-C's
audit, at `CM`, `prot` and `U` on the machine that stops a run at its budget, of an adversary whose cost the priced
sum covers, the compute account's work plus `pRead` per bit it read (`RealizesPearlCPriced CM.withStop`), and its
device makes `q` oracle queries over the compute window. The audit accepts wherever the verifier's verdict does,
and its amount `⌈W − pRead · read⌉` is at least the amount the verifier reads. No guarantee of the audit's is part
of it. -/
def PearlCAudited {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E))
    (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) {Q R S : Type} [Fintype Q] [DecidableEq Q] [Fintype R]
    [Fintype S] (CM : Pouw.PearlC.CostModel Q R S) (prot : Pouw.PearlC.Protocol Q R S) (U : Pouw.PearlC.Workload)
    (w : ℕ → ℕ) (t : ℕ) [Nonempty (PearlCCoins Q R S U w t)] (verdict : α₀ → Prop) (amount : α₀ → ℕ) (W : ℝ)
    (q : ℕ) : Prop :=
  ∀ P, ∃ (ι α ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩQ) (_ : Fintype ΩS)
      (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι) (au : Audited L E d α (PearlCCoins Q R S U w t) ΩQ ΩS)
      (out : PearlCCoins Q R S U w t × ΩQ × ΩS → α₀) (res : Resource) (a n : ℕ) (pc : Price) (pRead : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .compute ω) ∧
      (∀ ω, amount (out ω) ≤ ⌈W - pRead * au.audit.pouwRead ω⌉₊) ∧
      au.audit.acct res = au.audit.acct .compute ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .compute = ⟨a, n⟩ ∧ F.span j = Set.Ico a (a + n) ∧
      (∀ ω g, (au.run ω).A.x g ∈ au.chip ∪ au.mem → (au.usage ω).π g = (au.cls ω g).elim 0 pc) ∧
      d.rate .oracle * (au.audit.win .compute).len = q ∧
      Nonempty (RealizesPearlCPriced CM.withStop prot U w au.audit pc pRead)

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

/-- **The compute audit enforces work.** The window `(i, j)` is the compute audit's window `[a, a + n)` on the device
`chip ∪ mem`, the declared circuit's gates are those of an account `res` the compute audit charges, and the pricing
is the compute audit's price `pc` on each op class and nothing on a gate of none. Where the compute audit has its
per-run guarantee on the priced sum at certificate `W`, read price `pRead` and error `ε`, it enforces
`WorkAtLeast` at `⌈W − pRead · read⌉` with error `ε`, at the run of the audits' coins. -/
def ComputeWork : Prop :=
  ∀ {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] [Fintype ΩW] [Fintype ΩQ]
    [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩQ] [Nonempty ΩS] {d : Device ι} (au : Audited L E d α ΩW ΩQ ΩS)
    (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (res : Resource) (a n : ℕ) (pc : Price) (pRead W ε : ℝ),
    au.audit.acct res = au.audit.acct .compute → F.server i = au.chip ∪ au.mem → au.audit.win .compute = ⟨a, n⟩ →
    F.span j = Set.Ico a (a + n) →
    (∀ ω g, (au.run ω).A.x g ∈ au.chip ∪ au.mem → (au.usage ω).π g = (au.cls ω g).elim 0 pc) →
    au.audit.ComputeSoundPerRunPriced pc pRead W ε →
    (au.work F i j pRead W ε).Enforces (au.interaction res)

/-- **The compute audit enforces work, over a run.** At the verifier's output `a` the audit of window `(i, j)` has
the verdict `verdict a` and reads the amount `amount a`. Where the run is audited for work at the window
(`ComputeAudited`), the audit enforces `WorkAtLeast` at the amount the verifier reads, with error `ε`, in the run. -/
def ComputeWorkRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ),
    ComputeAudited I F i j verdict amount ε →
      (⟨verdict, fun a => WorkAtLeast F i j (amount a), ENNReal.ofReal ε⟩ :
        Narrowing α₀ (Computation L E)).Enforces I

/-- **PoUW enforces work, over a run.** Pearl-C's audit with `t` tickets weighted by `w`, on a cost model `CM` of
nonnegative cost with the gap property per coin at gap `g` and failure `δ`, and a workload `U` in its domain whose
reference work is `κ w`. At the verifier's output `a` the audit of window `(i, j)` has the verdict `verdict a` and
reads the amount `amount a`. Where the run is Pearl-C's audit of the machines at the window (`PearlCAudited`), at
the certificate `(1 − g) (1 − ε_s) ∑ W_ref` and `q` oracle queries, at most `2^64`, the audit enforces
`WorkAtLeast` at the amount the verifier reads, with error `(1 − ε_s)^t + δ(q, N)`, in the run. -/
def PouwWorkRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (Q R S : Type) [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S]
    (CM : Pouw.PearlC.CostModel Q R S),
    (∀ (prog : CM.Prog) (H : Q → R) (U : Pouw.PearlC.Workload) (act : ℕ → Pouw.PearlC.Codes)
      (σ : Pouw.PearlC.State) (s : S), 0 ≤ CM.cost prog H U act σ s) →
    ∀ (prot : Pouw.PearlC.Protocol Q R S) (D : Pouw.PearlC.Layout → Prop) (g : ℝ) (δ : ℕ → ℕ → ℝ),
    g < 1 → Pouw.PearlC.GGapPerCoin CM prot D g δ →
    ∀ U : Pouw.PearlC.Workload, U.InDomain prot D → ∀ (w : ℕ → ℕ) (κ : ℝ), 0 ≤ κ →
    (∀ u < U.layout.N, prot.Wref U.layout u = κ * w u) → ∀ (t : ℕ) (εs : ℝ), εs ≤ 1 →
    ∀ [Nonempty (PearlCCoins Q R S U w t)] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
      (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (q : ℕ), q ≤ 2 ^ 64 →
      PearlCAudited I F i j CM prot U w t verdict amount
        ((1 - g) * (1 - εs) * ∑ u ∈ Finset.range U.layout.N, prot.Wref U.layout u) q →
      (⟨verdict, fun a => WorkAtLeast F i j (amount a), ENNReal.ofReal ((1 - εs) ^ t + δ q U.layout.N)⟩ :
        Narrowing α₀ (Computation L E)).Enforces I

end Slowdown.Guarantees
