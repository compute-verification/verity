module

public import Definitions.Model.Amounts
public import Definitions.Model.Hardware
public import Definitions.Model.Resources
public import Definitions.Assumptions.Cut
public import Definitions.Slowdown.Cut.Toy

/-!
# Inference circuits and training circuits (trusted)

The model's sets in the vocabulary of the cut bound (`Definitions.Slowdown.Cut`), each a predicate on the
developer's circuit: what its servers did over the frame's ticks, with the registered inputs its baseline
(`Computation.circuit`).

* `InBlocks F k n U`, the set every chain of subprotocols narrows to: all but at most `U` of the circuit's computed
  gates divide into at most `n` blocks, each reading at most `k` gates outside the registered inputs.
* `Inference F c k n G`, what the policy and the proofs enforce: the declared gates, but for at most `G` of them,
  divide into at most `n` blocks, each of at most `c` gates reading at most `k` gates outside the registered inputs.
  It is "an inference circuit" said of the declared part of the developer's circuit (`Computation.declaredGates`)
  less the `G` gates the proofs leave out, the rest being what `UndeclaredAtMost` counts.
* `UndeclaredAtMost F U`, what compute accounting gives: at most `U` of the circuit's computed gates are outside
  the declared ones, where the work outside the declared circuit is at most `U` over the windows (`WorkAccounted`).
  `Frame.undeclaredWork` is the `U` the amounts of work give on a hardware: at each window, what its server's
  compute leaves beside the work accounted for.
* `TrainingCircuit F k ω q b o Y`, the prohibited set: the circuit is a `(k, q, ω, b)`-training circuit, a matmul
  structure whose operands are hard ((H) at `k`), whose exports are wide ((E) at `b`), no `ω + 1` of whose arrays
  are pairwise multiplied and each multiplied pair of which costs at least `q`, of more than `Y` MACs with at most
  `o` output wires a MAC. `ω = 3` is backpropagation, weights, activations and gradients multiplied in all three
  pairs.

Three clauses of the hardware model stand beside `H`: every computed gate uses at least one unit of its location's
compute (`Priced`), so a count of gates is at most the work, a gate reads at most `f` gates (`FanInAtMost`), and
every gate holds one bit (`Boolean`), so a count of gates read is a count of bits.

Two chains end in `InBlocks`, and `BlocksBounded` is the last step of both. With no device at the datacenter, the
declared blocks are the blocks and the undeclared gates and the declared gates left out the gates in none
(`InferenceBounded`, with `WorkAccounted` for the undeclared gates). With devices there, each server's window is a
block: it reads outside the registered inputs at most what its server carries across the cut that opens it and
what is delivered to it (`ReadsAccounted`), a server that holds `x_s` bits of the registered inputs carries at
most its memory less `x_s` outside them (`MemoryAccounted`), and one that is delivered `x_b` bits of them in a
window is delivered at most its links' capacity over the window less `x_b` outside them (`LinksAccounted`).

Each chain says what a training circuit needs outside what is accounted for (`Needs`), which is what the argument
over the resources reads (`Exhausted`). `TrainingNeedsWork`: where the declared circuit is inference blocks, a
training circuit does more work outside it, at some window, than any amounts whose sum the bound allows.
`TrainingNeedsReads`: a training circuit carries more than `s` bits outside the registered inputs into some window,
or is delivered more than `y` bits outside them in one.

`macBound` is the calculator: the most MACs of a training circuit that `n` inference blocks hold with `R` more
unaccounted for, `((p + √(p² + 4 (n (k + F α) + R))) / 2)²` at `p = F (k/2) √(n o / q)` and `F = √(2 (1 − 1/ω))`,
which at `R = 0` is `n μ`. `unaccountedMacs` is the `R` of `U` undeclared gates.

The witnesses of `InferenceBounded` are at the toy matmul (`Slowdown.Cut.Toy`) run on one leaf in one tick
(`ToyRun`), which is a training circuit of two MACs: with both MACs declared, a block each, its premises hold
together (`InferenceBounded_honest`), and with neither declared it holds without the limit on the undeclared gates
alone, at a bound of zero (`InferenceBounded_nontrivial`). With both declared and in no block it holds without the
charge for the gates left out, at the same bound (`InferenceBounded_nontrivial_excepted`).
-/

@[expose] public section

namespace Verity.Security

open Verity ResourceAccounting Finset Slowdown.Cut

variable {L E : Type*} [DecidableEq L] (F : Frame L)

/-- **The declared gates** of the developer's circuit: the declared gates its servers computed before the frame's
last tick. -/
noncomputable def Computation.declaredGates (M : Computation L E) : Finset (Fin M.run.A.N) :=
  M.declared ∩ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t)

/-- **The undeclared gates**: the computed gates of the developer's circuit outside the declared ones. -/
noncomputable def Computation.undeclared (M : Computation L E) : Finset (Fin (M.circuit F).D.N) :=
  (M.circuit F).D.computed \ M.declared

/-- **All but `U` gates are at most `n` blocks reading at most `k`**: all but at most `U` of the computed gates of
the developer's circuit divide into at most `n` blocks, each reading at most `k` gates outside the registered
inputs. -/
def InBlocks (k n U : ℕ) : Set (Computation L E) :=
  {M | ∃ B ≤ n, ∃ Q : Fin B → Finset (Fin (M.circuit F).D.N),
    (∀ u v, u ≠ v → Disjoint (Q u) (Q v)) ∧ univ.biUnion Q ⊆ (M.circuit F).D.computed ∧
    ((M.circuit F).D.computed \ univ.biUnion Q).card ≤ U ∧ ∀ u, ((M.circuit F).unregistered (Q u)).card ≤ k}

/-- **The declared gates, but for `G` of them, are at most `n` `(c, k)`-inference blocks**: all but at most `G` of
the declared computed gates of the developer's circuit divide into at most `n` blocks, each of at most `c` gates and
reading at most `k` gates outside the registered inputs. -/
def Inference (c k n G : ℕ) : Set (Computation L E) :=
  {M | ∃ B ≤ n, ∃ Q : Fin B → Finset (Fin (M.circuit F).D.N),
    (∀ u v, u ≠ v → Disjoint (Q u) (Q v)) ∧ univ.biUnion Q ⊆ (M.circuit F).D.computed ∩ M.declared ∧
    (((M.circuit F).D.computed ∩ M.declared) \ univ.biUnion Q).card ≤ G ∧
    ∀ u, (Q u).card ≤ c ∧ ((M.circuit F).unregistered (Q u)).card ≤ k}

/-- **At most `U` undeclared gates.** -/
def UndeclaredAtMost (U : ℕ) : Set (Computation L E) := {M | (M.undeclared F).card ≤ U}

/-- **Every computed gate uses at least one unit** of its location's compute. -/
def Priced : Set (Computation L E) := {M | ∀ g, M.run.A.isInput g = false → 1 ≤ M.usage.π g}

/-- **Every gate reads at most `f` gates.** -/
def FanInAtMost (f : ℕ) : Set (Computation L E) := {M | M.run.A.FanIn f}

/-- **Every gate holds one bit** (`Circuit.Boolean`). -/
def Boolean : Set (Computation L E) := {M | M.run.A.Boolean}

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

namespace ToyRun

/-- The toy matmul's circuit on one leaf, every gate at tick 0 in a cell of its own. -/
abbrev placed : Placed Unit where
  toCircuit := Toy.C
  x _ := ()
  t _ := 0
  cell g := g.val
  cell_inj := by decide +kernel

/-- The run: every gate holds 0, and the leaf holds its inputs at every tick. -/
abbrev actual : Actual.Run Unit where
  A := placed
  val := fun _ => 0
  faithful := fun _ _ => rfl
  held := fun y _ => univ.filter fun a => placed.isInput a = true ∧ placed.x a = y
  holding := ⟨fun _ _ _ ha => ⟨(mem_filter.1 ha).2.2, Or.inl (mem_filter.1 ha).2.1⟩,
    fun a ha => mem_filter.2 ⟨mem_univ a, ha, rfl⟩,
    fun g a _ hx s hs hsg => mem_filter.2 ⟨mem_univ a,
      hs.resolve_right (by have : s = 0 := Nat.le_zero.1 hsg; omega), hx⟩⟩

/-- The frame: the leaf as one server, over one window of one tick. -/
abbrev frame : Frame Unit := Frame.single {()} 1 ⟨1, fun j => j.val, fun _ _ h => h, rfl, rfl⟩

/-- The run with the gates `S` declared, nothing registered, and every gate using one unit of compute. -/
abbrev computation (S : Finset (Fin Toy.C.N)) : Computation Unit Unit :=
  ⟨actual, ⟨fun _ => 1, fun _ _ => ()⟩, ∅, fun _ h => absurd h (notMem_empty _), S⟩

end ToyRun

end Verity.Security

namespace Verity.Guarantees

open Verity ResourceAccounting Verity.Security Slowdown.Cut

/-- **Blocks hold few MACs of a training circuit.** A computation all but `U` of whose computed gates are at most
`n` blocks, each reading at most `k` gates outside the registered inputs, with every gate reading at most `f`, is
no `(k, q, ω, b)`-training circuit of more than `Y` MACs, for every `Y` at least `macBound` at the `R` of `U`
gates (`unaccountedMacs`). It is the cut bound with shared arrays, the gates in no block one block charged whole,
and it reads no hardware, no declared circuit and no audit. -/
def BlocksBounded : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (k n f U ω : ℕ) (q b o Y : ℝ), 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f U ω q b) ≤ Y →
    ∀ M : Computation L E, M ∈ InBlocks F k n U → M ∈ FanInAtMost f → M ∉ TrainingCircuit F k ω q b o Y

/-- **Inference blocks hold few MACs of a training circuit**: `BlocksBounded` at the declared blocks. A computation
whose declared gates, but for `G` of them, are at most `n` `(c, k)`-inference blocks, with at most `U` undeclared
gates and every gate reading at most `f`, is no `(k, q, ω, b)`-training circuit of more than `Y` MACs, for every
`Y` at least `macBound` at the `R` of `U + G` gates (`unaccountedMacs`). -/
def InferenceBounded : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (c k n f U G ω : ℕ) (q b o Y : ℝ), 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (U + G) ω q b) ≤ Y →
    ∀ M : Computation L E, M ∈ Inference F c k n G → M ∈ UndeclaredAtMost F U → M ∈ FanInAtMost f →
      M ∉ TrainingCircuit F k ω q b o Y

/-- **`InferenceBounded`'s premises hold together**, at a training circuit: the toy matmul with both MACs declared
is two `(1, 2)`-inference blocks with no gate left out and no undeclared gate, every gate reading at most two, and
it is a `(2, 1, 2, 1)`-training circuit of more than one MAC with one output wire a MAC. -/
def InferenceBounded_honest : Prop :=
  ToyRun.computation Finset.univ ∈ Inference ToyRun.frame 1 2 2 0 ∧
    ToyRun.computation Finset.univ ∈ UndeclaredAtMost ToyRun.frame 0 ∧
    ToyRun.computation Finset.univ ∈ FanInAtMost 2 ∧
    ToyRun.computation Finset.univ ∈ TrainingCircuit ToyRun.frame 2 2 1 1 1 1

/-- **`InferenceBounded` without the limit on the undeclared gates**: the toy matmul with no gate declared is no
inference block, every gate reading at most two, and has undeclared gates; the bound at no block and no undeclared
gate is zero, and it is a training circuit of more than one MAC. -/
def InferenceBounded_nontrivial : Prop :=
  macBound 0 2 2 1 1 1 (unaccountedMacs 0 2 2 0 2 1 1) ≤ 1 ∧ ToyRun.computation ∅ ∈ Inference ToyRun.frame 1 2 0 0 ∧
    ToyRun.computation ∅ ∈ FanInAtMost 2 ∧ ToyRun.computation ∅ ∉ UndeclaredAtMost ToyRun.frame 0 ∧
    ToyRun.computation ∅ ∈ TrainingCircuit ToyRun.frame 2 2 1 1 1 1

/-- **`InferenceBounded` without the charge for the gates left out**: the toy matmul with both MACs declared and in
no block has two declared gates left out and no undeclared gate, every gate reading at most two; the bound at no
block and no gate charged is at most one, and it is a training circuit of more than one MAC. -/
def InferenceBounded_nontrivial_excepted : Prop :=
  macBound 0 2 2 1 1 1 (unaccountedMacs 0 2 2 0 2 1 1) ≤ 1 ∧
    ToyRun.computation Finset.univ ∈ Inference ToyRun.frame 1 2 0 2 ∧
    ToyRun.computation Finset.univ ∈ UndeclaredAtMost ToyRun.frame 0 ∧
    ToyRun.computation Finset.univ ∈ FanInAtMost 2 ∧
    ToyRun.computation Finset.univ ∈ TrainingCircuit ToyRun.frame 2 2 1 1 1 1

/-- **The work outside the declared circuit bounds the undeclared gates.** A computation every computed gate of
which uses at least one unit, and which does at most `Z i j` work outside the declared circuit at each window
`(i, j)`, has at most `∑ i j, Z i j` undeclared gates. -/
def WorkAccounted : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (Z : Fin F.n → Fin F.cuts.J → ℕ) (M : Computation L E),
    M ∈ Priced → (∀ i j, M ∈ (F.work i j).OutsideAtMost Computation.declared (Z i j)) →
    M ∈ UndeclaredAtMost F (∑ i, ∑ j, Z i j)

/-- **A training circuit needs work outside an inference circuit.** Among the computations every computed gate of
which uses at least one unit and reads at most `f` gates, and whose declared gates, but for `G` of them, are at
most `n` `(c, k)`-inference blocks, a `(k, q, ω, b)`-training circuit of more than `Y` MACs does more than `Z i j`
work outside the declared circuit at some window `(i, j)`: for every `Z` and every `Y` at least `macBound` at the
`R` of `∑ i j, Z i j + G` gates (`unaccountedMacs`). What the training circuit shares with the declared circuit is
in the bound: `n` inference blocks hold at most `macBound n k ω q b o 0` of its MACs. -/
def TrainingNeedsWork : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (c k n f ω G : ℕ) (Z : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ),
    0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (∑ i, ∑ j, Z i j + G) ω q b) ≤ Y →
    Needs (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2) (fun _ => Computation.declared) (fun w => Z w.1 w.2)
      (Priced ∩ FanInAtMost f ∩ Inference F c k n G : Set (Computation L E)) (TrainingCircuit F k ω q b o Y)

/-- **A training circuit needs space outside the registered inputs, or bandwidth.** Among the computations within
the latencies of `hw`, every gate holding one bit, a `(s + y, q, ω, b)`-training circuit of more than `Y` MACs
carries more than `s` bits outside the registered inputs across the cut that opens some window, or is delivered
more than `y` bits outside them in some window: for every `Y` at least `macBound` at the frame's `n J` windows as
blocks. The registered inputs are what the training circuit shares with the fixed program, read freely. -/
def TrainingNeedsReads : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (ω s y : ℕ) (q b o Y : ℝ),
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    Needs (ι := (Fin F.n × Fin F.cuts.J) ⊕ (Fin F.n × Fin F.cuts.J))
      (Sum.elim (fun w => F.carried w.1 w.2) fun w => F.delivered w.1 w.2)
      (fun _ => Computation.registered) (Sum.elim (fun _ => s) fun _ => y)
      (Causal hw ∩ Boolean : Set (Computation L E)) (TrainingCircuit F (s + y) ω q b o Y)

/-- **The registered inputs held bound what a server carries in.** On a hardware `hw` the frame's servers are
locations of, a computation within memory whose server `i` holds at least `x_s` bits of the registered inputs at
the cut that opens window `j` carries at most `hw.M (F.server i) - x_s` bits outside them across it. -/
def MemoryAccounted : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (i : Fin F.n) (j : Fin F.cuts.J) (x_s : ℕ),
    F.On hw → ∀ M : Computation L E, M ∈ HeldWithin hw → M ∈ RegisteredHeldAtLeast F i j x_s →
      M ∈ CarriedAtMost F i j (hw.M (F.server i) - x_s)

/-- **The registered inputs delivered bound what else is delivered to a server.** On a hardware `hw`, a computation
within the links to whose server `i` they deliver at least `x_b` bits of the registered inputs in window `j` is
delivered at most `linkCapacity hw.ends hw.β (F.server i) * F.len j - x_b` bits outside them in it: what the
capacity of the links across the server's boundary, over the window's ticks, leaves beside them. -/
def LinksAccounted : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] (F : Frame L) (hw : Hardware L E) (i : Fin F.n)
    (j : Fin F.cuts.J) (x_b : ℕ) (M : Computation L E), M ∈ DeliveredWithin hw →
    M ∈ RegisteredDeliveredAtLeast F i j x_b →
      M ∈ (F.delivered i j).OutsideAtMost Computation.registered
        (linkCapacity hw.ends hw.β (F.server i) * F.len j - x_b)

/-- **What a server carries in and what is delivered to it bound what its windows read.** A computation within the
latencies of `hw`, every gate holding one bit, whose servers carry at most `s` bits outside the registered inputs
across each cut and are delivered at most `y` bits outside them in each window, has the windows as its blocks:
every computed gate of the developer's circuit is in one of the `F.n * F.cuts.J` windows, and a window reads at most
`s + y` gates outside the registered inputs. -/
def ReadsAccounted : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (s y : ℕ),
    ∀ M : Computation L E, M ∈ Causal hw → M ∈ Boolean →
      (∀ i j, M ∈ CarriedAtMost F i j s) →
      (∀ i j, M ∈ (F.delivered i j).OutsideAtMost Computation.registered y) →
      M ∈ InBlocks F (s + y) (F.n * F.cuts.J) 0

/-- **`ReadsAccounted` but for the windows of `bad`.** A computation within the latencies of `hw`, every gate
holding one bit, whose servers carry at most `s` bits outside the registered inputs across the cut that opens each
window outside `bad` and are delivered at most `y` bits outside them in it, and whose windows of `bad` each hold at
most `W` computed gates, has the windows outside `bad` as its blocks, each reading at most `s + y` gates outside
the registered inputs, with at most `bad.card * W` computed gates in none. -/
def ReadsAccountedBut : Prop :=
  ∀ {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (s y W : ℕ)
    (bad : Finset (Fin F.n × Fin F.cuts.J)) (M : Computation L E), M ∈ Causal hw → M ∈ Boolean →
      (∀ i j, (i, j) ∉ bad → M ∈ CarriedAtMost F i j s) →
      (∀ i j, (i, j) ∉ bad → M ∈ (F.delivered i j).OutsideAtMost Computation.registered y) →
      (∀ i j, (i, j) ∈ bad → (M.window F i j).card ≤ W) →
      M ∈ InBlocks F (s + y) (F.n * F.cuts.J) (bad.card * W)

end Verity.Guarantees
