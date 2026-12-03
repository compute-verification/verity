module

public import Definitions.System.Accounting.Audit
public import Definitions.Model.Amounts
public import Definitions.Pouw.PerRun
public import Definitions.Assumptions.Pouw
public import Definitions.Pouw.PearlC.W1Stop

/-!
# Compute: the work the declared circuit does (trusted)

The compute audit (PoUW) establishes work's amount. At a window that is its own on its own device, where it accepts
at certificate `W`, the declared circuit's gates do at least `⌈W − pRead · read⌉` work, `read` the bits the compute
account read from device memory on that run (`Audited.work`).

* `ComputeWork`: the audit enforces that with the error of its per-run guarantee on the priced sum
  (`ResourceAccounting.Run.ComputeSoundPerRunPriced`), whatever audit has that guarantee.
* `PouwWork`: Pearl-C's audit does, from the gap property per coin (`Pouw.PearlC.GGapPerCoin`), at the certificate
  `(1 − g) (1 − ε_s) ∑ W_ref` and the error `(1 − ε_s)^t + δ(q, N)`, `t` the tickets and `q` the device's oracle
  queries over the window.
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
    Subprotocol (ΩW × ΩQ × ΩS) (Computation L E) :=
  au.subprotocol .compute (fun ω => WorkAtLeast F i j ⌈W - pRead * au.audit.pouwRead ω⌉₊) ε

end Slowdown.Security.Audited

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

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
    (au.work F i j pRead W ε).Enforces (Game.draw (ΩW × ΩQ × ΩS)) (au.computation res)

/-- **PoUW enforces work.** `ComputeWork` at Pearl-C's audit with `t` tickets weighted by `w`: on a cost model `CM`
of nonnegative cost with the gap property per coin at gap `g` and failure `δ`, a workload `U` in its domain whose
reference work is `κ w`, and a compute audit that realizes Pearl-C's game on the machine that stops a run at its
budget, with the adversary's cost covered by the priced sum (`RealizesPearlCPriced CM.withStop`), the audit enforces
`WorkAtLeast` at `⌈(1 − g) (1 − ε_s) ∑ W_ref − pRead · read⌉` with error `(1 − ε_s)^t + δ(q, N)`, `q` the device's
oracle queries over the compute window, at most `2^64`. -/
def PouwWork : Prop :=
  ∀ {L : Type*} {E : Type} [DecidableEq L] (Q R S : Type) [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S]
    (CM : Pouw.PearlC.CostModel Q R S),
    (∀ (prog : CM.Prog) (H : Q → R) (U : Pouw.PearlC.Workload) (act : ℕ → Pouw.PearlC.Codes)
      (σ : Pouw.PearlC.State) (s : S), 0 ≤ CM.cost prog H U act σ s) →
    ∀ (P : Pouw.PearlC.Protocol Q R S) (D : Pouw.PearlC.Layout → Prop) (g : ℝ) (δ : ℕ → ℕ → ℝ),
    g < 1 → Pouw.PearlC.GGapPerCoin CM P D g δ →
    ∀ U : Pouw.PearlC.Workload, U.InDomain P D → ∀ (w : ℕ → ℕ) (κ : ℝ), 0 ≤ κ →
    (∀ u < U.layout.N, P.Wref U.layout u = κ * w u) → ∀ (t : ℕ) (εs : ℝ), εs ≤ 1 →
    ∀ [Nonempty (PearlCCoins Q R S U w t)] (ι α ΩQ ΩS : Type) [Fintype α] [DecidableEq α] [Fintype ΩQ] [Fintype ΩS]
      [Nonempty ΩQ] [Nonempty ΩS] (d : Device ι) (au : Audited L E d α (PearlCCoins Q R S U w t) ΩQ ΩS)
      (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (res : Resource) (a n : ℕ) (pc : Price) (pRead : ℝ),
      au.audit.acct res = au.audit.acct .compute → F.server i = au.chip ∪ au.mem → au.audit.win .compute = ⟨a, n⟩ →
      F.span j = Set.Ico a (a + n) →
      (∀ ω g, (au.run ω).A.x g ∈ au.chip ∪ au.mem → (au.usage ω).π g = (au.cls ω g).elim 0 pc) →
      d.rate .oracle * (au.audit.win .compute).len ≤ 2 ^ 64 →
      RealizesPearlCPriced CM.withStop P U w au.audit pc pRead →
      (au.work F i j pRead ((1 - g) * (1 - εs) * ∑ u ∈ Finset.range U.layout.N, P.Wref U.layout u)
        ((1 - εs) ^ t + δ (d.rate .oracle * (au.audit.win .compute).len) U.layout.N)).Enforces
        (Game.draw (PearlCCoins Q R S U w t × ΩQ × ΩS)) (au.computation res)

end Slowdown.Guarantees
