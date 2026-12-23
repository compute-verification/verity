import verity.protocols.Message

/-! A finite sampling design. Repeated challenge entries encode weights.
    One stage-two challenge can select several children of each parent.
    The two selectors are shared by execution and the coverage argument. -/
set_option autoImplicit false
namespace Verity

namespace SPOT

structure SamplingDesign (A R B : Type) where
  first : List A
  second : List R
  stageOne : A → List B
  children : B → Nat
  stageTwo : A → R → (b : B) → List (Fin (children b))

namespace SamplingDesign
variable {A R B : Type}

def pairs (s : SamplingDesign A R B) : List (A × R) :=
  s.first.flatMap fun a => s.second.map (Prod.mk a)

/-- Keep the parent with each local child index, in sampling order.
    Multiple occurrences are distinct invocations. -/
abbrev Child (s : SamplingDesign A R B) := (b : B) × Fin (s.children b)

def selected (s : SamplingDesign A R B) (w : A × R) : List s.Child :=
  (s.stageOne w.1).flatMap fun b => (s.stageTwo w.1 w.2 b).map (Sigma.mk b)

/-- Finite designs use one entry per possible bit string, least significant
    bit first. Repetition in the table implements a sampling weight. -/
def lookup {X : Type} (table : List X) (bits : Rounds.Message) : Option X :=
  if table.length = 2^bits.length then
    table[bits.foldr (fun b n => 2*n + b.toNat) 0]?
  else none

def decode (s : SamplingDesign A R B) (first second : Rounds.Message) : Option (A × R) := do
  return (← lookup s.first first, ← lookup s.second second)

/-- One local statement per child. Only the challenge tables determine
    which children to visit. A missing statement refuses the whole sample.
    An empty group produces a successful empty list. -/
def statements (s : SamplingDesign A R B) (raw : Rounds.Message × Rounds.Message)
    (encode : A → (b : B) → Fin (s.children b) → Option Rounds.Message) :
    Option (List Rounds.Message) := do
  let w ← s.decode raw.1 raw.2
  (s.selected w).mapM fun i => encode w.1 i.1 i.2

/-- Number of second challenges detecting each possible incorrect child.
    Counting membership once handles duplicate selections. -/
def detectionCounts (s : SamplingDesign A R B) (a : A) :=
  (s.stageOne a).flatMap fun b =>
    (List.finRange (s.children b)).map fun k =>
      s.second.countP fun r => (s.stageTwo a r b).contains k

def minDetections (s : SamplingDesign A R B) (a : A) :=
  (detectionCounts s a).min?.getD 0

/-- Upper bound on undetected pairs for a fixed set of incorrect
    parents. Repeated first challenges increase weight, never credit. -/
def undetected (s : SamplingDesign A R B) (M : B → Bool) : Nat :=
  let lost := s.first.filter fun a => !(s.stageOne a).all fun b => !M b
  s.first.length * s.second.length - (lost.map s.minDetections).sum

end SamplingDesign

end SPOT

variable {A R B : Type}

/-- A public error probability. Round down only after fixing the experiment. -/
structure ErrorRate where
  numerator : Nat
  denominator : Nat

def ErrorRate.valid (ε : ErrorRate) : Bool := ε.numerator < ε.denominator

def ErrorRate.allowance (ε : ErrorRate) (n : Nat) := n * ε.numerator / ε.denominator

end Verity
