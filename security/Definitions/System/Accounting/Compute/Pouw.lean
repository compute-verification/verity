module

public import Definitions.Model.Amounts
public import Definitions.Model.Argument
public import Definitions.Pouw.PerRun
public import Definitions.Assumptions.Pouw
public import Definitions.Pouw.PearlC.W1Stop

/-!
# PoUW: the work the declared circuit does (trusted)

PoUW establishes work's amount. Its game is Pearl-C's (`Pouw.PearlC`): the coins are the oracle, the salt and `t`
tickets; a prover is a program of Pearl-C's machine, which commits a trace and is charged a cost; and the audit
accepts where every ticket lands on a unit the trace has correct. Pearl-C's own guarantee is in that game, from the
gap property per coin (`Pouw.PearlC.GGapPerCoin`): a prover within `q` oracle calls is accepted while its cost is
below the certificate `(1 − g) (1 − ε_s) ∑ W_ref` with probability at most `(1 − ε_s)^t + δ(q, N)`.

What that says of the machines is a premise, `PearlCAudited`, PoUW's tie (`Interaction.Plays`): the run is that
game, and the declared gates do at least the prover's cost in work in the window. No statement derives it: Pearl-C's
machine prices a program, and nothing in it says which gates ran.

`PouwWorkRun`: with the premise, the audit enforces `WorkAtLeast` at the certificate, with Pearl-C's error.
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting

universe v

/-- **What Pearl-C charges, the declared gates did** (premise), at window `(i, j)`. The run is Pearl-C's game
(`Interaction.Plays`), its coins the oracle, the salt and `t` tickets weighted by `w`, against a program `A` of
Pearl-C's machine at `CM`, `prot` and `U`, the machine that stops a run at its budget, within `q` oracle calls.
The audit accepts, every ticket on a unit `A`'s trace has correct, wherever the verifier's verdict does; and the
program's computation is in `WorkAtLeast` at `A`'s cost on those coins. -/
def PearlCAudited {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) {Q R S : Type} [Fintype Q] [DecidableEq Q] [Fintype R]
    [Fintype S] (CM : Pouw.PearlC.CostModel Q R S) (prot : Pouw.PearlC.Protocol Q R S) (U : Pouw.PearlC.Workload)
    (w : ℕ → ℕ) (t : ℕ) [Nonempty (PearlCCoins Q R S U w t)] (verdict : α → Prop) (q : ℕ) : Prop :=
  I.Plays (.coin (PearlCCoins Q R S U w t) .ret) (fun (_ : Pouw.PearlC.Adversary CM.withStop) _ => PUnit.unit)
    {A | CallsWithinPearlC A U q}
    (fun A x => Pouw.AuditAccepts (Pouw.PearlC.correctSet prot U x.1 x.2.1 (A.trace U x.1 x.2.1)) x.2.2)
    (fun A x => WorkAtLeast F i j ⌈onlineCostPearlC A U x.1 x.2.1⌉₊) verdict

/-- **An audit of work at window `(i, j)`**, with the verdict `verdict` and the error `error`: the declared gates
do at least `x` work in the window. -/
def worked {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J)
    (verdict : α → Prop) (x : ℕ) (error : ENNReal) : Narrowing α (Computation L E) :=
  ⟨verdict, fun _ => WorkAtLeast F i j x, error⟩

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

/-- **PoUW enforces work.** Pearl-C's audit with `t` tickets weighted by `w`, on a cost model `CM` of nonnegative
cost with the gap property per coin at gap `g` and failure `δ`, and a workload `U` in its domain whose reference
work is `κ w`. Where what Pearl-C charges the declared gates did at window `(i, j)` (`PearlCAudited`), within `q`
oracle calls, at most `2^64`, the audit enforces `WorkAtLeast` at the certificate `⌈(1 − g) (1 − ε_s) ∑ W_ref⌉`,
with error `(1 − ε_s)^t + δ(q, N)`, in the run. -/
def PouwWorkRun : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (Q R S : Type) [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S]
    (CM : Pouw.PearlC.CostModel Q R S),
    (∀ (prog : CM.Prog) (H : Q → R) (U : Pouw.PearlC.Workload) (act : ℕ → Pouw.PearlC.Codes)
      (σ : Pouw.PearlC.State) (s : S), 0 ≤ CM.cost prog H U act σ s) →
    ∀ (prot : Pouw.PearlC.Protocol Q R S) (D : Pouw.PearlC.Layout → Prop) (g : ℝ) (δ : ℕ → ℕ → ℝ),
    g < 1 → Pouw.PearlC.GGapPerCoin CM prot D g δ →
    ∀ U : Pouw.PearlC.Workload, U.InDomain prot D → ∀ (w : ℕ → ℕ) (κ : ℝ), 0 ≤ κ →
    (∀ u < U.layout.N, prot.Wref U.layout u = κ * w u) → ∀ (t : ℕ) (εs : ℝ), εs ≤ 1 →
    ∀ [Nonempty (PearlCCoins Q R S U w t)] (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
      (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α → Prop) (q : ℕ), q ≤ 2 ^ 64 →
      PearlCAudited I F i j CM prot U w t verdict q →
      (worked F i j verdict ⌈(1 - g) * (1 - εs) * ∑ u ∈ Finset.range U.layout.N, prot.Wref U.layout u⌉₊
        (ENNReal.ofReal ((1 - εs) ^ t + δ q U.layout.N))).Enforces I

end Slowdown.Guarantees
