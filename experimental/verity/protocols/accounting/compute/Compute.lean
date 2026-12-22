import verity.protocols.Composition

/-! Compute accounting with one batch of PoUW and one two-stage SPOT
sample. The parent fixes the batch before either challenge. -/
set_option autoImplicit false
namespace Verity.Compute

/-- Each position identifies one candidate bit. The verifier checks
its prerequisites against the declaration. Each stage-one block has
the same number of stage-two blocks in this sampling design. -/
structure Batch (Pos Block : Type) where
  positions : List Pos
  needs : Pos → List Block
  children : Nat

variable {Pos Block : Type}

/-- Sample a row uniformly, then one common child index uniformly
after the inputs and outputs for all children in that row are fixed. -/
def Batch.stageOne (b : Batch Pos Block) : List (List Block) :=
  b.positions.map b.needs

/-- Count computed Boolean gates. The error allowance counts outcomes
of this design out of positions.length * children equally likely pairs. -/
structure Target where
  budget : Nat
  residual : Nat
  maxUndetected : Nat

/-- A deficit must cost at least n + 1 - (budget - residual)
positions. Each lost position forces detection on at least one pair. -/
def sufficient (n children : Nat) (t : Target) : Bool :=
  let pairs := n * children
  decide (0 < children ∧ t.residual < t.budget ∧ t.budget ≤ n + t.residual ∧
    t.maxUndetected < pairs ∧ pairs + t.budget ≤ t.maxUndetected + n + t.residual + 1)

end Verity.Compute

namespace Rounds
open Verity.Compute

/-- One open input, the same declaration as SPOT. The supplied PoUW
protocol checks the whole batch and returns one verifier bit. Recognition
checks the positions and their dependencies, including shared I/O.
Distinct identifiers alone cannot establish distinct work. -/
def computeAccounting {I : Inputs} {Pos Block : Type} [DecidableEq Pos]
    (v : Party) (pouw : List Pos → Protocol I)
    (recognise : Message → Batch Pos Block → Bool)
    (b : Batch Pos Block) (t : Target) : Except String (Protocol I) := do
  unless sufficient b.positions.length b.children t do throw "insufficient compute coverage"
  unless b.positions.Nodup && b.stageOne.all (!·.isEmpty) do throw "invalid compute nominations"
  let work := pouw b.positions
  unless work.outputs.length == 1 do throw "expected one PoUW verdict"
  let check := verdict (I := I) v [0] fun xs => xs.head?.any fun d => recognise d b
  (work ++ [check]).conjunction v 1

end Rounds
