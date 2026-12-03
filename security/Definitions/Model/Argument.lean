module

public import Definitions.Core.Draw

/-!
# The security argument (trusted)

Everything is a set of computations. A computation is everything the machines did. The feasible ones are a set `H`
and the prohibited ones a set `B`, and a subprotocol narrows the computation to a set. To the argument a subprotocol
at its public parameters is that narrowing (`Narrowing`): on the outcomes of a run, a verdict, the computations it
admits at the outcome (its admissible set) and an error. Its one guarantee is that it enforces its admissible set
(`Narrowing.Enforces`): against every developer, the verifier accepts an outcome whose computation is outside the
set with probability at most the error.
It is `Verity.Sound` at a claim that is a set of computations. The outcome carries the computation, seen by the
verifier or not, so a developer's strategy picks it; a developer may also be fixed outside the run, which is then
the verifier's coins alone, and a class of developers is a hypothesis on it. Nothing here says what of the outcome
the verifier sees: a statement says what it reads as where the verdict and the admissible set are functions of that,
the same for every developer.

Guarantees are built from guarantees in five ways, and errors only add:

* together (`Narrowing.all`, `Guarantees.Composed`): a list accepts where each does and admits what all do. A
  deployment is the list of the subprotocols it runs, and a monitoring period the list of its epochs'.
* behind a verdict (`Narrowing.behind`, `Guarantees.Stands`): a verdict that is sound for a subprotocol's verdict
  enforces its admissible set. An outer proof that an inner verifier accepted is such a verdict, and so is a release
  by the ZK server.
* on a sample (`Guarantees.Sampled`): a check of the sample's units, of a computation fixed before the sample, is a
  guarantee about all the units: those that are wrong are a set the sample would have hit.
* at its own coins (`Guarantees.OwnCoins`): a guarantee over one part's coins, at every value of the others', is
  one over all the run's coins, the developer fixed outside the run. An epoch's guarantee has this shape, and so
  has one audit's beside the others'.
* weakened (`Verity.Sound.mono`): a stricter verdict, a larger set, a larger error. An amount read off an
  admissible set is one.

The argument is `Guarantees.Argument`: where a subprotocol enforces its admissible set and no feasible computation
it admits is prohibited, the verifier accepts a computation that is feasible and prohibited with probability at
most the error. Its dual is `Guarantees.Passes`: a developer each subprotocol of a list rejects with some
probability is rejected by the list with at most their sum.

Nothing here names a subprotocol, a hardware or a prohibited computation. `Definitions.Model` gives `H`, `B` and the
sets that exclude `B` on `H`, and `Definitions.System` the subprotocols that enforce them.

An attester is a subprotocol (`Narrowing.attester`): it admits the computations of which its record is what it
observed, and that it enforces this is the trust in the device. A deployment with no attester has none in its list.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

/-- **A narrowing**: what a subprotocol at its public parameters is to the argument, on a run's outcomes `α` and
about computations `C`. -/
structure Narrowing (α : Type) (C : Type*) where
  /-- its verdict at an outcome -/
  accept : α → Prop
  /-- its admissible set: the computations it admits at an outcome -/
  admissible : α → Set C
  /-- its error -/
  error : ℝ≥0∞

namespace Narrowing

variable {α : Type} {C : Type*}

/-- **The subprotocol enforces its admissible set** in the run `g`, with `world a` the computation behind the
outcome `a`: the run is sound for "the computation is admitted" where the subprotocol accepts, with its error. -/
abbrev Enforces (p : Narrowing α C) (g : Game α) (world : α → C) : Prop :=
  Sound g p.accept (fun a => world a ∈ p.admissible a) p.error

/-- **Subprotocols run together**: the list accepts where each of its subprotocols does, admits what all of them
admit, and its error is theirs added. The empty list accepts every outcome and admits every computation. -/
def all (ps : List (Narrowing α C)) : Narrowing α C where
  accept a := ∀ p ∈ ps, p.accept a
  admissible a := {M | ∀ p ∈ ps, M ∈ p.admissible a}
  error := (ps.map (·.error)).sum

/-- **The subprotocol behind a verdict**: `accept'` in place of its verdict, the same admissible set, and to its
error added the error `κ` with which `accept'` is sound for its verdict. -/
def behind (p : Narrowing α C) (accept' : α → Prop) (κ : ℝ≥0∞) : Narrowing α C :=
  ⟨accept', p.admissible, κ + p.error⟩

/-- **An attester**: an auditor's device that observes `obs M` of the computation `M`. `record a` is what the
verifier reads of it at the outcome `a`, and `accept` the verifier's check of that record. It admits the
computations of which the record is the observation. -/
def attester {R : Type*} (accept : α → Prop) (obs : C → R) (record : α → R) (error : ℝ≥0∞) : Narrowing α C :=
  ⟨accept, fun a => {M | obs M = record a}, error⟩

end Narrowing

namespace Guarantees

/-- **Subprotocols that each enforce their admissible set enforce them together, with the errors added.** In one
run `g`, with `world a` the computation behind the outcome `a`: where each subprotocol of `ps` enforces its
admissible set, the verifier accepts for all of them an outcome whose computation one of them does not admit with
probability at most their errors' sum. -/
def Composed : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (world : α → C) (ps : List (Narrowing α C)),
    (∀ p ∈ ps, p.Enforces g world) → (Narrowing.all ps).Enforces g world

/-- **A verdict that is sound for a subprotocol's verdict enforces its admissible set.** Where the run is sound for
"`p` accepts" under the verdict `accept'` with error `κ`, and `p` enforces its admissible set, `p` behind `accept'`
does, with the errors added. -/
def Stands : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (world : α → C) (p : Narrowing α C) (accept' : α → Prop) (κ : ℝ≥0∞),
    Sound g accept' p.accept κ → p.Enforces g world → (p.behind accept' κ).Enforces g world

/-- **A check of a sample is a guarantee about every unit.** The run: the developer commits (`g`, with outcome `a`),
which fixes the units `bad a` at which the computation is wrong; the verifier flips the coins of the design `L`; and
the sample's units are checked (`check a ω`, with the verdict `accept a ω`). Where at every commitment and sample the
check is sound for "no unit of the sample is bad" with error `ε`, the run is sound, at every cutoff `δ`, for "the bad
units are a set the sample misses with probability more than `δ`", with error `δ + ε`. -/
def Sampled : Prop :=
  ∀ {α β U : Type} (g : Game α) (L : SamplingDesign U) (check : α → L.Ω → Game β) (accept : α → L.Ω → β → Prop)
    (bad : α → Finset U) (ε : ℝ≥0∞),
    (∀ a ω, Sound (check a ω) (accept a ω) (fun _ => Disjoint (L.draw ω) (bad a)) ε) →
    ∀ δ, Sound (g.bind fun a => .coin L.Ω fun ω => (check a ω).map fun b => (a, ω, b))
      (fun x => accept x.1 x.2.1 x.2.2) (fun x => δ < L.missProb (bad x.1)) (δ + ε)

/-- **A guarantee over a part's own coins is one over all the coins.** The run's coins are a coin `Ω t` for each
of its `T` parts, uniform and independent, and `world ξ` is the computation behind the coins `ξ`. Where at every
value `ξ` of the coins the subprotocol `p` enforces its admissible set over part `t`'s coin, the others' as in `ξ`,
it enforces it over all the coins, with the same error. The other parts' coins are advice the guarantee holds
against. The run is the coins alone: the developer is fixed outside it, and sends no message in it. -/
def OwnCoins : Prop :=
  ∀ {T : ℕ} {Ω : Fin T → Type} [∀ t, Fintype (Ω t)] [∀ t, Nonempty (Ω t)] {C : Type*} (world : (∀ t, Ω t) → C)
    (p : Narrowing (∀ t, Ω t) C) (t : Fin T),
    (∀ ξ, Sound (Game.draw (Ω t)) (fun a => p.accept (Function.update ξ t a))
      (fun a => world (Function.update ξ t a) ∈ p.admissible (Function.update ξ t a)) p.error) →
    p.Enforces (Game.draw (∀ t, Ω t)) world

/-- **The security argument**: `M ∈ H ∧ M ∈ p.admissible → M ∉ B`, over a run. Where the subprotocol `p` enforces
its admissible set and, at every outcome, no computation in `H` that `p` admits is in `B`, the verifier accepts an
outcome whose computation is in `H` and in `B` with probability at most `p`'s error. `H` is the feasible
computations and `B a` the prohibited ones at the outcome `a`. -/
def Argument : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (world : α → C) (p : Narrowing α C) (H : Set C) (B : α → Set C),
    p.Enforces g world → (∀ a, ∀ M ∈ p.admissible a, M ∈ H → M ∉ B a) →
    Sound g p.accept (fun a => world a ∈ H → world a ∉ B a) p.error

/-- **A developer each subprotocol passes, the list passes.** A strategy `honest` that each subprotocol `p` of `ps`
rejects with probability at most `η p` is rejected by the list with probability at most their sum. -/
def Passes : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (honest : g.Strategy) (ps : List (Narrowing α C))
    (η : Narrowing α C → ℝ≥0∞), (∀ p ∈ ps, Game.prob (fun a => ¬ p.accept a) g honest ≤ η p) →
    Game.prob (fun a => ¬ (Narrowing.all ps).accept a) g honest ≤ (ps.map η).sum

end Guarantees

end Verity
