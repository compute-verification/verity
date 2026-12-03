module

public import Definitions.Core.Draw

/-!
# The security argument (trusted)

Everything is a set of computations. A computation is everything the machines did. The feasible ones are a set `H`
and the prohibited ones a set `B`, and a subprotocol narrows the computation to a set: at its public parameters it
is, on the outcomes of a run's interaction, a verdict, the set of computations it enforces at the outcome (its
property) and an error (`Subprotocol`). Its one guarantee is that it enforces its property (`Subprotocol.Enforces`):
against every developer, the verifier accepts an outcome whose computation is outside the property with probability
at most the error. It is `Verity.Sound` at a claim that is a set of computations.

Guarantees are built from guarantees in four ways, and in each the errors add:

* together (`Subprotocol.all`, `Guarantees.Composed`): a list accepts where each does and enforces every property.
  A deployment is the list of the subprotocols it runs, and a period the list of its phases'.
* behind a verdict (`Subprotocol.behind`, `Guarantees.Stands`): a verdict that is sound for a subprotocol's verdict
  enforces its property. An outer proof that an inner verifier accepted is such a verdict, and so is a release by
  the ZK server.
* on a sample (`Guarantees.Sampled`): a check of the sampled units, of a computation fixed before the sample, is a
  guarantee about all the units: those that are wrong are a set the sample would have hit.
* weakened (`Verity.Sound.mono`): a stricter verdict, a larger property, a larger error. An amount read off a
  property is one.

The argument is `Guarantees.Argument`: where a subprotocol enforces its property and no feasible computation with
that property is prohibited, the verifier accepts a computation that is feasible and prohibited with probability at
most the error. Its dual is `Guarantees.Passes`: a developer each subprotocol of a list rejects with some
probability is rejected by the list with at most their sum.

Nothing here names a subprotocol, a hardware or a prohibited computation. `Definitions.Model` gives `H`, `B` and the
properties that exclude `B` on `H`, and `Definitions.System` the subprotocols that enforce them.

An attester is a subprotocol (`Subprotocol.attester`): its property is that its record is what it observed of the
computation, and that it enforces it is the trust in the device. A deployment with no attester has none in its
list.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

/-- **A subprotocol** at its public parameters, on a run's outcomes `α`, about computations `C`. -/
structure Subprotocol (α : Type) (C : Type*) where
  /-- its verdict at an outcome -/
  accept : α → Prop
  /-- the computations it enforces at an outcome -/
  property : α → Set C
  /-- its error -/
  error : ℝ≥0∞

namespace Subprotocol

variable {α : Type} {C : Type*}

/-- **The subprotocol enforces its property** in the run `g`, with `world a` the computation behind the outcome `a`:
the run is sound for "the computation is in the property" where the subprotocol accepts, with its error. -/
abbrev Enforces (p : Subprotocol α C) (g : Game α) (world : α → C) : Prop :=
  Sound g p.accept (fun a => world a ∈ p.property a) p.error

/-- **Subprotocols run together**: the list accepts where each of its subprotocols does, enforces every one's
property, and its error is theirs added. The empty list accepts everything and enforces nothing. -/
def all (ps : List (Subprotocol α C)) : Subprotocol α C where
  accept a := ∀ p ∈ ps, p.accept a
  property a := {M | ∀ p ∈ ps, M ∈ p.property a}
  error := (ps.map (·.error)).sum

/-- **The subprotocol behind a verdict**: `accept'` in place of its verdict, the same property, and to its error
added the error `κ` with which `accept'` is sound for its verdict. -/
def behind (p : Subprotocol α C) (accept' : α → Prop) (κ : ℝ≥0∞) : Subprotocol α C :=
  ⟨accept', p.property, κ + p.error⟩

/-- **An attester**: an auditor's device that observes `obs M` of the computation `M`. `record a` is what the
verifier reads of it at the outcome `a`, and `accept` the verifier's check of that record. Its property is that the
record is the observation. -/
def attester {R : Type*} (accept : α → Prop) (obs : C → R) (record : α → R) (error : ℝ≥0∞) : Subprotocol α C :=
  ⟨accept, fun a => {M | obs M = record a}, error⟩

end Subprotocol

namespace Guarantees

/-- **Subprotocols that each enforce their property enforce them together, with the errors added.** In one run `g`,
with `world a` the computation behind the outcome `a`: where each subprotocol of `ps` enforces its property, the
verifier accepts for all of them an outcome whose computation is outside one of their properties with probability
at most their errors' sum. -/
def Composed : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (world : α → C) (ps : List (Subprotocol α C)),
    (∀ p ∈ ps, p.Enforces g world) → (Subprotocol.all ps).Enforces g world

/-- **A verdict that is sound for a subprotocol's verdict enforces its property.** Where the run is sound for "`p`
accepts" under the verdict `accept'` with error `κ`, and `p` enforces its property, `p` behind `accept'` does, with
the errors added. -/
def Stands : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (world : α → C) (p : Subprotocol α C) (accept' : α → Prop) (κ : ℝ≥0∞),
    Sound g accept' p.accept κ → p.Enforces g world → (p.behind accept' κ).Enforces g world

/-- **A check of a sample is a guarantee about every unit.** The run: the developer commits (`g`, with outcome `a`),
which fixes the units `bad a` at which the computation is wrong; the verifier draws a sample of the design `L`; and
the sampled units are checked (`check a ω`, with the verdict `accept a ω`). Where at every commitment and sample the
check is sound for "no sampled unit is bad" with error `ε`, the run is sound, at every cutoff `δ`, for "the bad units
are a set the sample misses with probability more than `δ`", with error `δ + ε`. -/
def Sampled : Prop :=
  ∀ {α β U : Type} (g : Game α) (L : SamplingDesign U) (check : α → L.Ω → Game β) (accept : α → L.Ω → β → Prop)
    (bad : α → Finset U) (ε : ℝ≥0∞),
    (∀ a ω, Sound (check a ω) (accept a ω) (fun _ => Disjoint (L.draw ω) (bad a)) ε) →
    ∀ δ, Sound (g.bind fun a => .coin L.Ω fun ω => (check a ω).map fun b => (a, ω, b))
      (fun x => accept x.1 x.2.1 x.2.2) (fun x => δ < L.missProb (bad x.1)) (δ + ε)

/-- **The security argument**: `M ∈ H ∧ M ∈ p.property → M ∉ B`, over a run. Where the subprotocol `p` enforces its
property and, at every outcome, no computation in `H` with that property is in `B`, the verifier accepts an outcome
whose computation is in `H` and in `B` with probability at most `p`'s error. `H` is the feasible computations and
`B a` the prohibited ones at the outcome `a`. -/
def Argument : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (world : α → C) (p : Subprotocol α C) (H : Set C) (B : α → Set C),
    p.Enforces g world → (∀ a, ∀ M ∈ p.property a, M ∈ H → M ∉ B a) →
    Sound g p.accept (fun a => world a ∈ H → world a ∉ B a) p.error

/-- **A developer each subprotocol passes, the list passes.** A strategy `honest` that each subprotocol `p` of `ps`
rejects with probability at most `η p` is rejected by the list with probability at most their sum. -/
def Passes : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (honest : g.Strategy) (ps : List (Subprotocol α C))
    (η : Subprotocol α C → ℝ≥0∞), (∀ p ∈ ps, Game.prob (fun a => ¬ p.accept a) g honest ≤ η p) →
    Game.prob (fun a => ¬ (Subprotocol.all ps).accept a) g honest ≤ (ps.map η).sum

end Guarantees

end Verity
