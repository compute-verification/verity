module

public import verity.protocols.accounting.compute.Batch
public import verity.protocols.Composition
public import verity.protocols.proof.SPOT

/-! Nominate positions for compute accounting. Each position needs a set of stage-one
    blocks. A sampling design can check several children of each block. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Compute

structure Threshold where
  minSurvivors : Nat
  error : ErrorRate

variable {Pos R Block : Type}

/-- One uniform position, then the same uniform child index in every
    prerequisite. This is one choice of design. -/
def Batch.uniform (b : Batch Pos Block) (n : Nat) : SPOT.Table Pos (Fin n) Block :=
  ⟨b.positions, List.finRange n, b.needs, fun _ => n, fun _ r _ => [r]⟩

/-- Every stage-two block has one group. Pick a position, then one
    group shared by all its prerequisites. Check the whole group.
    The number of groups is public. Membership may be private. -/
def Batch.grouped (b : Batch Pos Block) (groups : Nat) (children : Block → Nat)
    (group : (j : Block) → Fin (children j) → Fin groups) : SPOT.Table Pos Nat Block :=
  ⟨b.positions, List.range groups, b.needs, children, fun _ r j =>
    (List.finRange (children j)).filter fun k => (group j k).val == r⟩

/-- Each lost position rules out at least one challenge pair. -/
def checkGroupedCoverage (n groups : Nat) (t : Threshold) : Bool :=
  let total := n * groups
  t.error.valid && decide (0 < total ∧ 0 < t.minSurvivors ∧ t.minSurvivors ≤ n ∧
    total - (n + 1 - t.minSurvivors) ≤ t.error.allowance total)

/-- The first challenge picks a nominated position. Its prerequisites
    are exactly the blocks selected by stage one. -/
def Batch.ofTable (s : SPOT.Table Pos R Block) : Batch Pos Block := ⟨s.first,s.stageOne⟩

-- Uniform designs need no sorting.
def sortedCounts (xs : List Nat) :=
  if xs.all (· == xs.headD 0) then xs else xs.mergeSort

/-- Worst case for a deficit of at least n + 1 - m positions. Sum the
    guarantees of the least detectable positions, counting each once. -/
def maxUndetected (s : SPOT.Table Pos R Block) (m : Nat) : Nat :=
  let n := s.first.length
  let counts := sortedCounts (s.first.map s.minDetections)
  n * s.second.length - (counts.take (n + 1 - m)).sum

/-- This specialization identifies first challenges with distinct
    positions. A sampling weight can never create another position. -/
def checkCoverage [DecidableEq Pos] (s : SPOT.Table Pos R Block) (t : Threshold) : Bool :=
  let n := s.first.length
  let total := n * s.second.length
  t.error.valid && s.first.Nodup && s.first.all (fun a =>
    !(s.stageOne a).isEmpty && (s.stageOne a).all (fun b => 0 < s.children b)) &&
    decide (0 < total ∧ 0 < t.minSurvivors ∧ t.minSurvivors ≤ n ∧
    maxUndetected s t.minSurvivors ≤ t.error.allowance total)

end Verity.Compute

namespace Rounds
open Verity Verity.Compute

/-- Recognition ties the Batch.ofTable and their prerequisites to the
    declaration. SPOT must run the same design with the stated challenges. -/
def computeAccounting {I : Inputs} {Pos R Block : Type} [DecidableEq Pos]
    (v : Party) (buildCheck : List Pos → Protocol (Local I) (Fin 1) Unit)
    (recognise : Message → SPOT.Table Pos R Block → Bool)
    (s : SPOT.Table Pos R Block) (t : Threshold) : Except String (Protocol (Local I) (Fin 1) Unit) := do
  unless checkCoverage s t do throw "insufficient compute coverage"
  let work ← parallelChecks v [buildCheck s.first]
  return work.append <|
    .step (.test v fun xs => xs.head?.any fun d => recognise d s) #v[0] <|
    .step (.all v) #v[1,2] (.ret fun _ => 3)

/-- For a fixed design, build the two children of the period together.
    Only the SPOT child needs normalization. The eligibility check and
    the proof see the same design, including both challenge tables. -/
def computeWithSpot {I : Inputs} {p v : Party} {X Pos R Block : Type} [DecidableEq Pos]
    (s : SPOT.Table Pos R Block) (threshold : Threshold)
    (buildCheck : List Pos → Protocol (Local I) (Fin 1) Unit)
    (recognise : Message → SPOT.Table Pos R Block → Bool)
    (witness : I p X) (first second : I v Message × Nat)
    (width : Nat) (commit : X → Pos → List Block → Option Message)
    (encode : Message → Message → Pos → Block → Nat → Option Message)
    (capacity : Nat) (argument : Fin capacity → Protocol (Send I p v) (Fin 1) (Fin 1)) :
    Except String (Protocol (Send I p v) (Fin 1) Unit × Protocol (Local I) (Fin 1) Unit) := do
  unless s.first.length == 2^first.2 && s.second.length == 2^second.2 do
    throw "SPOT challenge widths disagree with the sampling design"
  unless s.fits capacity do throw "SPOT sample exceeds proof capacity"
  let accounting ← computeAccounting v buildCheck recognise s threshold
  let proof := spot witness first second width commit (fun _ => some s.sampler)
      (SPOT.Table.lookup s.first) (SPOT.Table.lookup s.second) encode capacity argument
  return (proof,accounting)

end Rounds
