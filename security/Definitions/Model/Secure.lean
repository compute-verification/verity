module

public import Definitions.Model.Amounts
public import Definitions.Model.Bound
public import Definitions.Model.Witness

/-!
# No computation is feasible, accounted for and prohibited

The model's statement, over its three sets (`Secure`): `𝓗 ∩ 𝒜 ∩ ℬ = ∅`, with `𝓗` the feasible computations
(`Definitions.Model.Hardware`), `𝒜` those consistent with the amounts (`Definitions.Model.Amounts`) and `ℬ` the
prohibited ones (`Definitions.Model.Bad`), at a count at least the bound on training (`Definitions.Model.Bound`).

`TrainingBounded` is the same with what a reference training algorithm shares with the declared circuit as a
fourth set, the policy's clause of what is enforced, and `ℬ` whatever is shared: `𝓗 ∩ 𝒜 ∩ SharesAtMost ∩ ℬ = ∅`.

A statement assumes the clauses of `𝓗` it reads. `WorkBounded` is the statement where work is all that is accounted
for. It reads one clause of `𝓗`, the compute rate, and one of `𝒜`, work, and asks nothing of the training bound:
`WorkWithin ∩ WorkAtLeast ∩ SharesAtMost ∩ ℬ = ∅` at a count at least the unaccounted work. `MemoryBounded` is the
statement where the memory and bandwidth audits cover every window. It reads the other three clauses, latency,
memory and the links, and nothing of compute, at a count at least the training bound's at the unaccounted bits.

`Secure` is of the lock's `exclusion` kind, and has its witnesses at the run of `Definitions.Model.Witness`,
listed under the lock's `witnesses`:

* `Secure_honest`: its premises hold together, at the run with every gate the declared circuit's and the fit bound;
* `Secure_nontrivial`, `Secure_nontrivial_accounted`, `Secure_nontrivial_bound`, `Secure_nontrivial_holds`: at the run
  with no gate the declared circuit's, which holds a reference training algorithm of one counted multiplication, each
  of its four premises fails in turn while the others hold, and so does its conclusion. So the statement is false
  with the feasible set, the audits' amounts, the count or the training bound's proof dropped.

`WorkBounded` has its witnesses at the same run with its window missed: its premises hold together
(`WorkBounded_honest`), and it is false with the compute rate, the amount of work, what is shared or the count
dropped (`WorkBounded_nontrivial`, `WorkBounded_nontrivial_accounted`, `WorkBounded_nontrivial_shared`,
`WorkBounded_nontrivial_bound`). `MemoryBounded` has its at the run with its window covered: its premises hold
together (`MemoryBounded_honest`), and it is false with the memory clause or the links' dropped
(`MemoryBounded_nontrivial`, `MemoryBounded_nontrivial_delivered`).
-/

@[expose] public section

namespace Slowdown.Guarantees

open Slowdown.Security Slowdown.Security.Witness

/-- **No computation is feasible, accounted for and prohibited**:
`M ∈ H hw ∧ M ∈ A F x_s x_b x_w y_b → M ∉ B F tb sh Y`.
At a frame `F`, amounts `x_s`, `x_b`, `x_w` and `y_b`, a hardware `hw` the frame's servers are locations of (`F.On`),
a training bound `tb` that holds (`Training.Holds`), shared amounts `sh` and a count `Y` at least the bound on
training on that hardware (`F.BoundAtMost`): a computation that is feasible on the hardware (`H hw`) and consistent
with what the audits account for (`A F x_s x_b x_w y_b`) holds no reference training algorithm of more than `Y`
counted multiplications that meets the training bound's premises (`B F tb sh Y`).

`A` reads the frame and the amounts and nothing of `hw`, `tb`, `sh` or `Y`: what a run establishes
(`RunAccounted`) is `M ∈ A`, and this statement is applied to it afterwards, at each hardware and each training bound
one asks about. The training bound is the statement's one parameter for the route to a bound on training: the fit
bound is `Training.fit` at a recipe.

Each set is written applied to `M`, which is membership in it unfolded. -/
def Secure : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (x_s x_b x_w y_b : ℕ)
    (hw : ResourceAccounting.Hardware L E) (tb : Training) (sh : Shared) (Y : ℝ), F.On hw → tb.Holds → F.BoundAtMost hw x_s x_b x_w y_b tb sh Y →
    ∀ M : Computation L E, H hw M ∧ A F x_s x_b x_w y_b M → ¬ B F tb sh Y M

/-- **No computation is feasible, accounted for, apart from training and prohibited**:
`M ∈ H hw ∧ M ∈ A F x_s x_b x_w y_b ∧ M ∈ SharesAtMost F tb sh → M ∉ Prohibited F tb Y`.
`Secure` with the shared amounts moved from the prohibited set to what is enforced: at `Secure`'s frame, amounts,
hardware, training bound and count, a computation that is feasible, consistent with what the audits account for, and
in which every reference training algorithm shares at most `sh` with the declared circuit holds no reference
training algorithm of more than `Y` counted multiplications. Each of the bound's inputs is one set's parameter: the
hardware `𝓗`'s, the amounts `𝒜`'s, the shared amounts the policy's clause's, and the count `ℬ`'s. -/
def TrainingBounded : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (x_s x_b x_w y_b : ℕ)
    (hw : ResourceAccounting.Hardware L E) (tb : Training) (sh : Shared) (Y : ℝ), F.On hw → tb.Holds →
    F.BoundAtMost hw x_s x_b x_w y_b tb sh Y →
    ∀ M : Computation L E, M ∈ H hw → M ∈ A F x_s x_b x_w y_b → M ∈ SharesAtMost F tb sh → M ∉ Prohibited F tb Y

/-- **No computation is within the compute rate, accounted for in work, apart from training and prohibited**:
`M ∈ WorkWithin hw ∧ (∀ i j, M ∈ WorkAtLeast F i j x_w) ∧ M ∈ SharesAtMost F tb sh → M ∉ Prohibited F tb Y`.
At a frame `F` whose every window the memory and bandwidth audits miss, an amount of work `x_w i j` at each server
and window, a hardware `hw` the frame's servers are locations of, any training bound `tb`, shared amounts `sh` and a
count `Y` at least the unaccounted work over the frame's windows (`F.unaccountedWork`): a computation that uses at
most the hardware's compute (`WorkWithin hw`), whose declared circuit does at least `x_w i j` work in each window,
and in which every reference training algorithm shares at most `sh` with the declared circuit holds no reference
training algorithm of more than `Y` counted multiplications. It reads nothing of the hardware's latencies, memory or
links, and the training bound need not hold: a counted multiplication uses a unit of its location's compute
(`Trains.load`), whatever the algorithm. -/
def WorkBounded : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (x_w : Fin F.n → Fin F.cuts.J → ℕ)
    (hw : ResourceAccounting.Hardware L E) (tb : Training) (sh : Shared) (Y : ℝ), F.On hw →
    F.missed = Finset.univ → (F.unaccountedWork hw Finset.univ x_w sh : ℝ) ≤ Y →
    ∀ M : Computation L E, M ∈ WorkWithin hw → (∀ i j, M ∈ WorkAtLeast F i j (x_w i j)) →
      M ∈ SharesAtMost F tb sh → M ∉ Prohibited F tb Y

/-- **No computation is within the latencies, memory and links, accounted for in bits, apart from training and
prohibited**, where the memory and bandwidth audits cover every window of the frame `F`. At amounts `x_s`, `x_b` and
`y_b`, a hardware `hw` the frame's servers are locations of, a training bound `tb` that holds and is defined at the
unaccounted bits (`F.unaccounted`), shared amounts `sh` and a count `Y` at least the training bound's count at those
bits over the frame's windows: a computation causal at the hardware's latencies and within its memory and its links,
whose declared circuit holds at least `x_s` bits and is delivered at least `x_b` of at most `y_b` at each window, and
in which every reference training algorithm shares at most `sh` with the declared circuit holds no reference
training algorithm of more than `Y` counted multiplications. It reads nothing of the hardware's compute. -/
def MemoryBounded : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] (F : Frame L) (x_s x_b y_b : ℕ)
    (hw : ResourceAccounting.Hardware L E) (tb : Training) (sh : Shared) (Y : ℝ), F.On hw → tb.Holds →
    F.missed = ∅ → tb.Valid (F.unaccounted hw x_s x_b y_b sh : ℕ) →
    tb.bound (F.n * F.cuts.J) (F.unaccounted hw x_s x_b y_b sh : ℕ) ≤ Y →
    ∀ M : Computation L E, M ∈ Causal hw → M ∈ HeldWithin hw → M ∈ DeliveredWithin hw →
      (∀ i j, M ∈ HeldAtLeast F i j x_s ∧ M ∈ DeliveredAtLeast F i j x_b ∧ M ∈ DeliveredAtMost F i j y_b) →
      M ∈ SharesAtMost F tb sh → M ∉ Prohibited F tb Y

/-- **`Secure`'s premises hold together** at the run with every gate the declared circuit's, on the hardware of
one unit of work a tick, one bit of memory and one bit a tick of link, with the window covered: the run is a run
(`Faithful`, `Holding`), its server a location of the hardware, the audits account for all the server's memory, all
its link carries and all its work, the fit bound holds, and its count is `0`. -/
def Secure_honest : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧ (frame ∅).On (hw 1 1 1) ∧ fitted.Holds ∧
    (frame ∅).BoundAtMost (hw 1 1 1) 1 1 1 1 fitted apart 0 ∧ H (hw 1 1 1) served ∧ A (frame ∅) 1 1 1 1 served

/-- **`Secure` without the feasible set**: on a server that carries no bit, the run with no gate the declared
circuit's is consistent with audits that account for nothing, at the fit bound `1/4`; it is not feasible, and it is
prohibited at that count. -/
def Secure_nontrivial : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧ (frame ∅).On (hw 1 0 1) ∧ fitted.Holds ∧
    (frame ∅).BoundAtMost (hw 1 0 1) 0 0 0 1 fitted apart (1 / 4) ∧ A (frame ∅) 0 0 0 1 trained ∧
    ¬ H (hw 1 0 1) trained ∧ ¬ ¬ B (frame ∅) fitted apart (1 / 4) trained

/-- **`Secure` without the audits' amounts**: on the server that carries one bit, the run with no gate the declared
circuit's is feasible, at the fit bound `0` of audits that account for everything; it is not consistent with those
audits, and it is prohibited at that count. -/
def Secure_nontrivial_accounted : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧ (frame ∅).On (hw 1 1 1) ∧ fitted.Holds ∧
    (frame ∅).BoundAtMost (hw 1 1 1) 1 1 1 1 fitted apart 0 ∧ H (hw 1 1 1) trained ∧
    ¬ A (frame ∅) 1 1 1 1 trained ∧ ¬ ¬ B (frame ∅) fitted apart 0 trained

/-- **`Secure` without the count**: on the server that carries one bit, the run with no gate the declared circuit's
is feasible and consistent with audits that account for nothing; the count `0` is below their fit bound, and the run
is prohibited at it. -/
def Secure_nontrivial_bound : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧ (frame ∅).On (hw 1 1 1) ∧ fitted.Holds ∧
    H (hw 1 1 1) trained ∧ A (frame ∅) 0 0 0 1 trained ∧
    ¬ (frame ∅).BoundAtMost (hw 1 1 1) 0 0 0 1 fitted apart 0 ∧ ¬ ¬ B (frame ∅) fitted apart 0 trained

/-- **`Secure` without the training bound's proof**: at the training bound with no premise and the count `0`
(`free`), the run with no gate the declared circuit's is feasible and consistent with audits that account for
nothing, and the bound on training is `0`; the training bound does not hold, and the run is prohibited at that
count. -/
def Secure_nontrivial_holds : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧ (frame ∅).On (hw 1 1 1) ∧
    (frame ∅).BoundAtMost (hw 1 1 1) 0 0 0 1 free apart 0 ∧ H (hw 1 1 1) trained ∧
    A (frame ∅) 0 0 0 1 trained ∧
    ¬ free.Holds ∧ ¬ ¬ B (frame ∅) free apart 0 trained

/-- **`WorkBounded`'s premises hold together** at the run with every gate the declared circuit's, on the hardware of
one unit of work a tick, with the window missed: its server is a location of the hardware, the run is within the
compute rate, its declared circuit does the one unit of work the server does, a reference training algorithm shares
at most one counted multiplication with it, and the count is that one. -/
def WorkBounded_honest : Prop :=
  (frame Finset.univ).On (hw 1 1 1) ∧ (frame Finset.univ).missed = Finset.univ ∧
    ((frame Finset.univ).unaccountedWork (hw 1 1 1) Finset.univ (fun _ _ => 1) ⟨0, 0, 1⟩ : ℝ) ≤ 1 ∧
    served ∈ WorkWithin (hw 1 1 1) ∧ (∀ i j, served ∈ WorkAtLeast (frame Finset.univ) i j 1) ∧
    served ∈ SharesAtMost (frame Finset.univ) fitted ⟨0, 0, 1⟩

/-- **`WorkBounded` without the compute rate**: on a server that does no work, the run with no gate the declared
circuit's shares nothing and is consistent with work that accounts for nothing, at the count `0`; it is not within
the compute rate, and it is prohibited at that count. -/
def WorkBounded_nontrivial : Prop :=
  (frame Finset.univ).On (hw 0 1 1) ∧ (frame Finset.univ).missed = Finset.univ ∧
    ((frame Finset.univ).unaccountedWork (hw 0 1 1) Finset.univ (fun _ _ => 0) apart : ℝ) ≤ 0 ∧
    (∀ i j, trained ∈ WorkAtLeast (frame Finset.univ) i j 0) ∧ trained ∈ SharesAtMost (frame Finset.univ) fitted apart ∧
    trained ∉ WorkWithin (hw 0 1 1) ∧ trained ∈ Prohibited (frame Finset.univ) fitted 0

/-- **`WorkBounded` without the amount of work**: on the server that does one unit of work a tick, the run with no
gate the declared circuit's is within the compute rate and shares nothing, at the count `0` of work that accounts
for everything; its declared circuit does not do that work, and it is prohibited at that count. -/
def WorkBounded_nontrivial_accounted : Prop :=
  (frame Finset.univ).On (hw 1 1 1) ∧ (frame Finset.univ).missed = Finset.univ ∧
    ((frame Finset.univ).unaccountedWork (hw 1 1 1) Finset.univ (fun _ _ => 1) apart : ℝ) ≤ 0 ∧
    trained ∈ WorkWithin (hw 1 1 1) ∧ trained ∈ SharesAtMost (frame Finset.univ) fitted apart ∧
    ¬ (∀ i j, trained ∈ WorkAtLeast (frame Finset.univ) i j 1) ∧ trained ∈ Prohibited (frame Finset.univ) fitted 0

/-- **`WorkBounded` without what is shared**: the run with every gate the declared circuit's is within the compute
rate and its declared circuit does all the server's work, at the count `0` of nothing shared; a reference training
algorithm shares its counted multiplication with the declared circuit, and the run is prohibited at that count. -/
def WorkBounded_nontrivial_shared : Prop :=
  (frame Finset.univ).On (hw 1 1 1) ∧ (frame Finset.univ).missed = Finset.univ ∧
    ((frame Finset.univ).unaccountedWork (hw 1 1 1) Finset.univ (fun _ _ => 1) apart : ℝ) ≤ 0 ∧
    served ∈ WorkWithin (hw 1 1 1) ∧ (∀ i j, served ∈ WorkAtLeast (frame Finset.univ) i j 1) ∧
    served ∉ SharesAtMost (frame Finset.univ) fitted apart ∧ served ∈ Prohibited (frame Finset.univ) fitted 0

/-- **`WorkBounded` without the count**: `WorkBounded_honest`'s run, hardware, amount and shared amounts; the count
`0` is below the unaccounted work, and the run is prohibited at it. -/
def WorkBounded_nontrivial_bound : Prop :=
  (frame Finset.univ).On (hw 1 1 1) ∧ (frame Finset.univ).missed = Finset.univ ∧ served ∈ WorkWithin (hw 1 1 1) ∧
    (∀ i j, served ∈ WorkAtLeast (frame Finset.univ) i j 1) ∧
    served ∈ SharesAtMost (frame Finset.univ) fitted ⟨0, 0, 1⟩ ∧
    ¬ ((frame Finset.univ).unaccountedWork (hw 1 1 1) Finset.univ (fun _ _ => 1) ⟨0, 0, 1⟩ : ℝ) ≤ 0 ∧
    served ∈ Prohibited (frame Finset.univ) fitted 0

/-- **`MemoryBounded`'s premises hold together** at the run with every gate the declared circuit's, on the hardware
of one bit of memory and one bit a tick of link, with the window covered, at the fit bound of a recipe that two
weights reach the target of: its server is a location of the hardware, the fit bound holds, the run is within the
latencies, memory and links, its declared circuit holds the server's one bit and is delivered the link's one, a
reference training algorithm shares at most those two bits with it, the fit bound is defined at them, and its count
there is `1`. -/
def MemoryBounded_honest : Prop :=
  (frame ∅).On (hw 1 1 1) ∧ (Training.fit ⟨2, 2, 1, 1⟩).Holds ∧ (frame ∅).missed = ∅ ∧
    (Training.fit ⟨2, 2, 1, 1⟩).Valid ((frame ∅).unaccounted (hw 1 1 1) 1 1 1 ⟨1, 1, 0⟩ : ℕ) ∧
    (Training.fit ⟨2, 2, 1, 1⟩).bound ((frame ∅).n * (frame ∅).cuts.J)
      ((frame ∅).unaccounted (hw 1 1 1) 1 1 1 ⟨1, 1, 0⟩ : ℕ) ≤ 1 ∧
    served ∈ Causal (hw 1 1 1) ∧ served ∈ HeldWithin (hw 1 1 1) ∧ served ∈ DeliveredWithin (hw 1 1 1) ∧
    (∀ i j, served ∈ HeldAtLeast (frame ∅) i j 1 ∧ served ∈ DeliveredAtLeast (frame ∅) i j 1 ∧
      served ∈ DeliveredAtMost (frame ∅) i j 1) ∧
    served ∈ SharesAtMost (frame ∅) (Training.fit ⟨2, 2, 1, 1⟩) ⟨1, 1, 0⟩

/-- **`MemoryBounded` without the memory clause**: on a server that carries no bit, the run with no gate the declared
circuit's is within the latencies and the links, shares nothing and is consistent with audits that account for
nothing, at the fit bound `1/4`; it is not within the memory, and it is prohibited at that count. -/
def MemoryBounded_nontrivial : Prop :=
  (frame ∅).On (hw 1 0 1) ∧ fitted.Holds ∧ (frame ∅).missed = ∅ ∧
    fitted.Valid ((frame ∅).unaccounted (hw 1 0 1) 0 0 1 apart : ℕ) ∧
    fitted.bound ((frame ∅).n * (frame ∅).cuts.J) ((frame ∅).unaccounted (hw 1 0 1) 0 0 1 apart : ℕ) ≤ 1 / 4 ∧
    trained ∈ Causal (hw 1 0 1) ∧ trained ∈ DeliveredWithin (hw 1 0 1) ∧
    (∀ i j, trained ∈ HeldAtLeast (frame ∅) i j 0 ∧ trained ∈ DeliveredAtLeast (frame ∅) i j 0 ∧
      trained ∈ DeliveredAtMost (frame ∅) i j 1) ∧
    trained ∈ SharesAtMost (frame ∅) fitted apart ∧
    trained ∉ HeldWithin (hw 1 0 1) ∧ trained ∈ Prohibited (frame ∅) fitted (1 / 4)

/-- **`MemoryBounded` without the links' clause**: over a link that carries no bit, the run with no gate the declared
circuit's is within the latencies and the memory, shares nothing and is consistent with audits that account for
nothing, at the fit bound `1/4`; it is not within the links, and it is prohibited at that count. -/
def MemoryBounded_nontrivial_delivered : Prop :=
  (frame ∅).On (hw 1 1 0) ∧ fitted.Holds ∧ (frame ∅).missed = ∅ ∧
    fitted.Valid ((frame ∅).unaccounted (hw 1 1 0) 0 0 1 apart : ℕ) ∧
    fitted.bound ((frame ∅).n * (frame ∅).cuts.J) ((frame ∅).unaccounted (hw 1 1 0) 0 0 1 apart : ℕ) ≤ 1 / 4 ∧
    trained ∈ Causal (hw 1 1 0) ∧ trained ∈ HeldWithin (hw 1 1 0) ∧
    (∀ i j, trained ∈ HeldAtLeast (frame ∅) i j 0 ∧ trained ∈ DeliveredAtLeast (frame ∅) i j 0 ∧
      trained ∈ DeliveredAtMost (frame ∅) i j 1) ∧
    trained ∈ SharesAtMost (frame ∅) fitted apart ∧
    trained ∉ DeliveredWithin (hw 1 1 0) ∧ trained ∈ Prohibited (frame ∅) fitted (1 / 4)

end Slowdown.Guarantees
