module

public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Assumptions.Cut

/-!
# Inference circuits and training circuits (trusted)

The model's sets in the vocabulary of the cut bound (`Definitions.Slowdown.Cut`), each a predicate on the
developer's circuit: what its servers did over the frame's ticks, with the registered inputs its baseline
(`Computation.circuit`).

* `Inference F c k n`, what the policy enforces: the declared gates divide into at most `n` blocks, each of at most
  `c` gates reading at most `k` gates outside the registered inputs. It is "an inference circuit" said of the
  declared part of the developer's circuit (`Computation.declaredGates`), the rest being what `UndeclaredAtMost`
  counts.
* `UndeclaredAtMost F U`, what compute accounting gives: at most `U` of the circuit's computed gates are outside
  the declared ones. `Frame.undeclaredWork` is the `U` the amounts of work give on a hardware: at each window, what
  its server's compute leaves beside the work accounted for.
* `TrainingCircuit F k ω q b o Y`, the prohibited set: the circuit is a `(k, q, ω, b)`-training circuit, a matmul
  structure whose operands are hard ((H) at `k`), whose exports are wide ((E) at `b`), no `ω + 1` of whose arrays
  are pairwise multiplied and each multiplied pair of which costs at least `q`, of more than `Y` MACs with at most
  `o` output wires a MAC. `ω = 3` is backpropagation, weights, activations and gradients multiplied in all three
  pairs.

Two clauses of the hardware model stand beside `H`: every computed gate uses at least one unit of its location's
compute (`Priced`), so a count of gates is at most the work, and a gate reads at most `f` gates (`FanInAtMost`).

`macBound` is the calculator: the most MACs of a training circuit that `n` inference blocks hold with `R` more
unaccounted for, `((p + √(p² + 4 (n (k + F α) + R))) / 2)²` at `p = F (k/2) √(n o / q)` and `F = √(2 (1 − 1/ω))`,
which at `R = 0` is `n μ`. `unaccountedMacs` is the `R` of `U` undeclared gates.
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting Finset Slowdown.Cut

variable {L E : Type*} [DecidableEq L] (F : Frame L)

/-- **The declared gates** of the developer's circuit: the declared gates its servers computed before the frame's
last tick. -/
noncomputable def Computation.declaredGates (M : Computation L E) : Finset (Fin M.run.A.N) :=
  M.declared ∩ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t)

/-- **The undeclared gates**: the computed gates of the developer's circuit outside the declared ones. -/
noncomputable def Computation.undeclared (M : Computation L E) : Finset (Fin (M.circuit F).D.N) :=
  (M.circuit F).D.computed \ M.declared

/-- **The declared gates are at most `n` `(c, k)`-inference blocks**: the declared computed gates of the developer's
circuit divide into at most `n` blocks, each of at most `c` gates and reading at most `k` gates outside the
registered inputs. -/
def Inference (c k n : ℕ) : Set (Computation L E) :=
  {M | ∃ B ≤ n, ∃ Q : Fin B → Finset (Fin (M.circuit F).D.N),
    (∀ u v, u ≠ v → Disjoint (Q u) (Q v)) ∧ univ.biUnion Q = (M.circuit F).D.computed ∩ M.declared ∧
    ∀ u, (Q u).card ≤ c ∧ ((M.circuit F).unregistered (Q u)).card ≤ k}

/-- **At most `U` undeclared gates.** -/
def UndeclaredAtMost (U : ℕ) : Set (Computation L E) := {M | (M.undeclared F).card ≤ U}

/-- **Every computed gate uses at least one unit** of its location's compute. -/
def Priced : Set (Computation L E) := {M | ∀ g, M.run.A.isInput g = false → 1 ≤ M.usage.π g}

/-- **Every gate reads at most `f` gates.** -/
def FanInAtMost (f : ℕ) : Set (Computation L E) := {M | M.run.A.FanIn f}

/-- **The training circuits of more than `Y` MACs**, the prohibited set: the developer's circuit is a
`(k, q, ω, b)`-training circuit. It has a matmul structure `W` of more than `Y` MACs with at most `o` output wires a
MAC, each word of a matmul its own value (`ValuesInjective`), whose matmuls read arrays no `ω + 1` of which are
pairwise multiplied (`Arrays`), array `r` at the price `β r` a value and each multiplied pair at least `q`
(`CostsAtLeast`), with (H) at those prices and sets of words `k` gates cut off, and (E) at `b`. -/
def TrainingCircuit (k ω : ℕ) (q b o Y : ℝ) : Set (Computation L E) :=
  {M | ∃ (ι ρ V : Type) (_ : Fintype ι) (_ : DecidableEq ι) (_ : Fintype ρ) (_ : DecidableEq V)
    (W : Work (M.circuit F).D ι) (G : SimpleGraph ρ) (A : ρ → Finset (Finset (Fin (M.circuit F).D.N)))
    (e : ι → ρ × ρ) (β : ρ → ℝ) (val : Finset (Fin (M.circuit F).D.N) → V),
    (∀ r, 0 ≤ β r) ∧ Arrays W G A e ω ∧ ValuesInjective W val ∧ CostsAtLeast e β q ∧
      Assumptions.Hardness (M.circuit F) A val β k ∧ Assumptions.Exports W b ∧ (W.O : ℝ) ≤ o * W.N ∧ Y < W.N}

/-- **The undeclared gates the amounts of work leave** on the hardware `hw`: at each window, what its server's
compute over the window's ticks leaves beside the `x_w i j` units of work accounted for there. A window with no
verdict has the amount zero. -/
def Frame.undeclaredWork (hw : Hardware L E) (x_w : Fin F.n → Fin F.cuts.J → ℕ) : ℕ :=
  ∑ i, ∑ j, (hw.compute (F.server i) * F.len j - x_w i j)

/-- **What `U` undeclared gates add** to the MACs `n` inference blocks hold, each gate reading at most `f`:
`(1 + f) U + F (k/2) √(n f U / (q b))` at `F = √(2 (1 − 1/ω))` (`shareF`). -/
noncomputable def unaccountedMacs (n k f U ω : ℕ) (q b : ℝ) : ℝ :=
  (1 + f) * U + shareF ω * (k / 2 * √(n * f * U / (q * b)))

/-- **The MACs of a training circuit that `n` inference blocks hold**, with `R` more unaccounted for:
`((p + √(p² + 4 (n (k + F α) + R))) / 2)²` at `p = F (k/2) √(n o / q)`, `α = ½ √(k³ / (q b))` (`alphaHE`) and
`F = √(2 (1 − 1/ω))` (`shareF`). -/
noncomputable def macBound (n k ω : ℕ) (q b o R : ℝ) : ℝ :=
  ((shareF ω * (k / 2 * √(n * o / q)) +
    √((shareF ω * (k / 2 * √(n * o / q))) ^ 2 + 4 * (n * (k + shareF ω * alphaHE k q b) + R))) / 2) ^ 2

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security Slowdown.Cut

/-- **Inference blocks hold few MACs of a training circuit.** A computation whose declared gates are at most `n`
`(c, k)`-inference blocks, with at most `U` undeclared gates and every gate reading at most `f`, is no
`(k, q, ω, b)`-training circuit of more than `Y` MACs, for every `Y` at least `macBound` at the `R` of the
undeclared gates (`unaccountedMacs`). It is the cut bound with shared arrays, the undeclared gates one block
charged whole, and it reads no hardware and no audit. -/
def InferenceBounded : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (c k n f U ω : ℕ) (q b o Y : ℝ), 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f U ω q b) ≤ Y →
    ∀ M : Computation L E, M ∈ Inference F c k n → M ∈ UndeclaredAtMost F U → M ∈ FanInAtMost f →
      M ∉ TrainingCircuit F k ω q b o Y

/-- **The work accounted for bounds the undeclared gates.** On a hardware `hw` the frame's servers are locations
of, a computation within the compute rate, every computed gate using at least one unit, whose declared gates do at
least `x_w i j` work at each window `(i, j)`, has at most `F.undeclaredWork hw x_w` undeclared gates. -/
def WorkAccounted : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (x_w : Fin F.n → Fin F.cuts.J → ℕ), F.On hw →
    ∀ M : Computation L E, M ∈ WorkWithin hw → M ∈ Priced → (∀ i j, M ∈ WorkAtLeast F i j (x_w i j)) →
      M ∈ UndeclaredAtMost F (F.undeclaredWork hw x_w)

end Slowdown.Guarantees
