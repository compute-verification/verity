import verity.protocols.Composition
import verity.protocols.proof.Sampling

/-! Nominate positions for PoUW. Each position needs a set of stage-one
    blocks. A sampling design can check several children of each block. -/
set_option autoImplicit false
namespace Verity.Compute

structure Batch (Pos Block : Type) where
  positions : List Pos
  needs : Pos → List Block

structure Target where
  minSurvivors : Nat
  error : ErrorRate

variable {Pos R Block : Type}

/-- One uniform position, then the same uniform child index in every
    prerequisite. This is one choice of design. -/
def Batch.uniform (b : Batch Pos Block) (n : Nat) : SPOT.SamplingDesign Pos (Fin n) Block :=
  ⟨b.positions, List.finRange n, b.needs, fun _ => n, fun _ r _ => [r]⟩

/-- Every stage-two block has one group. Pick a position, then one
    group shared by all its prerequisites. Check the whole group.
    The number of groups is public. Membership may be private. -/
def Batch.grouped (b : Batch Pos Block) (groups : Nat) (children : Block → Nat)
    (group : (j : Block) → Fin (children j) → Fin groups) : SPOT.SamplingDesign Pos Nat Block :=
  ⟨b.positions, List.range groups, b.needs, children, fun _ r j =>
    (List.finRange (children j)).filter fun k => (group j k).val == r⟩

/-- Each lost position rules out at least one challenge pair. -/
def groupedSufficient (n groups : Nat) (t : Target) : Bool :=
  let total := n * groups
  t.error.valid && decide (0 < total ∧ 0 < t.minSurvivors ∧ t.minSurvivors ≤ n ∧
    total - (n + 1 - t.minSurvivors) ≤ t.error.allowance total)

/-- The first challenge picks a nominated position. Its prerequisites
    are exactly the blocks selected by stage one. -/
def nominations (s : SPOT.SamplingDesign Pos R Block) : Batch Pos Block := ⟨s.first,s.stageOne⟩

-- Uniform designs need no sorting.
def sortedCounts (xs : List Nat) :=
  if xs.all (· == xs.headD 0) then xs else xs.mergeSort

/-- Worst case for a deficit of at least n + 1 - m positions. Sum the
    guarantees of the least detectable positions, counting each once. -/
def maxPositive (s : SPOT.SamplingDesign Pos R Block) (m : Nat) : Nat :=
  let n := s.first.length
  let counts := sortedCounts (s.first.map s.minDetections)
  n * s.second.length - (counts.take (n + 1 - m)).sum

/-- This specialization identifies first challenges with distinct
    positions. A sampling weight can never create another position. -/
def sufficient [DecidableEq Pos] (s : SPOT.SamplingDesign Pos R Block) (t : Target) : Bool :=
  let n := s.first.length
  let total := n * s.second.length
  t.error.valid && s.first.Nodup && s.first.all (fun a =>
    !(s.stageOne a).isEmpty && (s.stageOne a).all (fun b => 0 < s.children b)) &&
    decide (0 < total ∧ 0 < t.minSurvivors ∧ t.minSurvivors ≤ n ∧
    maxPositive s t.minSurvivors ≤ t.error.allowance total)

end Verity.Compute

namespace Rounds
open Verity Verity.Compute

/-- Recognition ties the nominations and their prerequisites to the
    declaration. SPOT must run the same design with the stated challenges. -/
def computeAccounting {I : Inputs} {Pos R Block : Type} [DecidableEq Pos]
    (v : Party) (pouw : List Pos → Protocol I)
    (recognise : Message → SPOT.SamplingDesign Pos R Block → Bool)
    (s : SPOT.SamplingDesign Pos R Block) (t : Target) : Except String (Protocol I) := do
  unless sufficient s t do throw "insufficient compute coverage"
  let work := pouw s.first
  unless work.outputs.length == 1 do throw "expected one PoUW verdict"
  let check := verdict (I := I) v [0] fun xs => xs.head?.any fun d => recognise d s
  (work ++ [check]).conjunction v 1

end Rounds
