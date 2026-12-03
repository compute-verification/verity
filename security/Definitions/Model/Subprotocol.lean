module

public import Definitions.Core.Game

/-!
# A subprotocol, and subprotocols run together (trusted)

The form every subprotocol's guarantee has. At its public parameters a subprotocol is, on the outcomes of a run's
interaction: its verdict, the set of computations it enforces at the outcome (its amount, read off what the verifier
sees), and its error. It enforces its property when the run is sound for it (`Verity.Sound`): the verifier accepts an
outcome whose computation is outside the property with probability at most the error.

Subprotocols run together accept where each does, enforce every one's property and add their errors
(`Subprotocol.all`), and `Guarantees.Composed` is that they do. So what a deployment enforces is read off the list of
subprotocols it runs, at their parameters. Nothing here names a subprotocol.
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

end Subprotocol

namespace Guarantees

/-- **Subprotocols that each enforce their property enforce them together, with the errors added.** In one run `g`,
with `world a` the computation behind the outcome `a`: where each subprotocol of `ps` enforces its property, the
verifier accepts for all of them an outcome whose computation is outside one of their properties with probability
at most their errors' sum. -/
def Composed : Prop :=
  ∀ {α : Type} {C : Type*} (g : Game α) (world : α → C) (ps : List (Subprotocol α C)),
    (∀ p ∈ ps, p.Enforces g world) → (Subprotocol.all ps).Enforces g world

end Guarantees

end Verity
