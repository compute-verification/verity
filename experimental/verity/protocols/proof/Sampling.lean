import verity.circuits.Partition
import verity.protocols.Message

set_option autoImplicit false
namespace Verity
namespace SPOT

/-- A and R are the two challenge types. The partition supplies only the
    number of children of each parent. Stage two selects one ordered
    sample across all selected parents. Exhaustion is different from []. -/
structure SamplingDesign (A R : Type) {B : Type} (children : B → Nat) where
  stageOne : A → List B
  stageTwo : A → R → Option (List (Partition.Child children))
  selected_parent : ∀ a r xs, stageTwo a r = some xs → ∀ i ∈ xs, i.fst ∈ stageOne a

namespace SamplingDesign
variable {A R B : Type} {children : B → Nat}

/-- For a procedural sampler that returns indices in the selected
    parents, check scope before any statements are made. -/
def joint [DecidableEq B] (first : A → List B)
    (second : A → R → Option (List (Partition.Child children))) :
    SamplingDesign A R children where
  stageOne := first
  stageTwo a r :=
    let parents := first a
    (second a r).filter fun xs => xs.all fun i => i.fst ∈ parents
  selected_parent := by
    intro a r xs h i hi
    simp only [Option.filter_eq_some_iff] at h
    exact of_decide_eq_true (List.all_eq_true.mp h.2 i hi)

def statements (s : SamplingDesign A R children) (a : A) (r : R)
    (encode : (b : B) → Fin (children b) → Option Rounds.Message) :
    Option (List Rounds.Message) := do
  let xs ← s.stageTwo a r
  xs.mapM fun i => encode i.fst i.snd

end SamplingDesign

/-- One fixed-width statement per selected child, in order. -/
def batch (width : Nat) (xs : List Rounds.Message) : Option Rounds.Message :=
  if 0 < width ∧ ∀ x ∈ xs, x.length = width then some xs.flatten else none

/-- A finite construction for counting small designs. Repeated entries
    give weights. All parents see the same second challenge. -/
structure Table (A R B : Type) where
  first : List A
  second : List R
  stageOne : A → List B
  children : B → Nat
  perParent : A → R → (b : B) → List (Fin (children b))

namespace Table
variable {A R B : Type}

def pairs (s : Table A R B) : List (A × R) :=
  s.first.flatMap fun a => s.second.map (Prod.mk a)

/-- Keep the parent with each local child index, in sampling order.
    Multiple occurrences are distinct invocations. -/
abbrev Child (s : Table A R B) := Partition.Child s.children

def selected (s : Table A R B) (w : A × R) : List s.Child :=
  (s.stageOne w.1).flatMap fun b => (s.perParent w.1 w.2 b).map (Sigma.mk b)

/-- Reserve one invocation per occurrence in the largest sample.
    An individual sample can be empty. A zero-slot verifier always rejects. -/
def fits (s : Table A R B) (capacity : Nat) : Bool :=
  0 < capacity && s.first.all fun a =>
    s.second.all fun r => (s.selected (a,r)).length ≤ capacity

def design (s : Table A R B) : SamplingDesign A R s.children where
  stageOne := s.stageOne
  stageTwo a r := some (s.selected (a,r))
  selected_parent := by
    intro a r xs h i hi
    cases h
    obtain ⟨b,hb,hk⟩ := List.mem_flatMap.mp hi
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hk
    exact hb

def sampler (s : Table A R B) : (n : B → Nat) × SamplingDesign A R n :=
  ⟨s.children,s.design⟩

/-- Finite designs use one entry per possible bit string, least significant
    bit first. Repetition in the table implements a sampling weight. -/
def lookup {X : Type} (table : List X) (bits : Rounds.Message) : Option X :=
  if table.length = 2^bits.length then
    table[bits.foldr (fun b n => 2*n + b.toNat) 0]?
  else none

def decode (s : Table A R B) (first second : Rounds.Message) : Option (A × R) := do
  return (← lookup s.first first, ← lookup s.second second)

/-- One local statement per child. Only the challenge tables determine
    which children to visit. A missing statement refuses the whole sample.
    An empty group produces a successful empty list. -/
def statements (s : Table A R B) (raw : Rounds.Message × Rounds.Message)
    (encode : A → (b : B) → Fin (s.children b) → Option Rounds.Message) :
    Option (List Rounds.Message) := do
  let w ← s.decode raw.1 raw.2
  s.design.statements w.1 w.2 (encode w.1)

/-- Number of second challenges detecting each possible incorrect child.
    Counting membership once handles duplicate selections. -/
def detectionCounts (s : Table A R B) (a : A) :=
  (s.stageOne a).flatMap fun b =>
    (List.finRange (s.children b)).map fun k =>
      s.second.countP fun r => (s.perParent a r b).contains k

def minDetections (s : Table A R B) (a : A) :=
  (detectionCounts s a).min?.getD 0

/-- Upper bound on undetected pairs for a fixed set of incorrect
    parents. Repeated first challenges increase weight, never credit. -/
def undetected (s : Table A R B) (M : B → Bool) : Nat :=
  let lost := s.first.filter fun a => !(s.stageOne a).all fun b => !M b
  s.first.length * s.second.length - (lost.map s.minDetections).sum

end Table

end SPOT

/-- A public error probability. Round down only after fixing the experiment. -/
structure ErrorRate where
  numerator : Nat
  denominator : Nat

def ErrorRate.valid (ε : ErrorRate) : Bool := ε.numerator < ε.denominator

def ErrorRate.allowance (ε : ErrorRate) (n : Nat) := n * ε.numerator / ε.denominator

end Verity
