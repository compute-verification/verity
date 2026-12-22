/-! A finite sampling design. Repeated challenge entries encode weights.
    One stage-two challenge can select several children of each parent.
    The two selectors are shared by execution and the coverage argument. -/
set_option autoImplicit false
namespace Verity

structure SampleDesign (A R B : Type) where
  first : List A
  second : List R
  stageOne : A → List B
  children : B → Nat
  stageTwo : A → R → (b : B) → List (Fin (children b))

variable {A R B : Type}

namespace SampleDesign

def pairs (s : SampleDesign A R B) : List (A × R) :=
  s.first.flatMap fun a => s.second.map (Prod.mk a)

/-- Number of second challenges detecting each possible incorrect child.
    Counting membership once handles duplicate selections. -/
def detectionCounts (s : SampleDesign A R B) (a : A) :=
  (s.stageOne a).flatMap fun b =>
    (List.finRange (s.children b)).map fun k =>
      s.second.countP fun r => (s.stageTwo a r b).contains k

def minDetections (s : SampleDesign A R B) (a : A) :=
  (detectionCounts s a).min?.getD 0

/-- Upper bound on undetected pairs for a fixed set of incorrect
    parents. Repeated first challenges increase weight, never credit. -/
def undetected (s : SampleDesign A R B) (M : B → Bool) : Nat :=
  let lost := s.first.filter fun a => !(s.stageOne a).all fun b => !M b
  s.first.length * s.second.length - (lost.map s.minDetections).sum

end SampleDesign

/-- A public error probability. Round down only after fixing the experiment. -/
structure ErrorRate where
  numerator : Nat
  denominator : Nat

def ErrorRate.valid (ε : ErrorRate) : Bool := ε.numerator < ε.denominator

def ErrorRate.allowance (ε : ErrorRate) (n : Nat) := n * ε.numerator / ε.denominator

end Verity
