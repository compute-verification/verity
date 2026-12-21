import security.Complexity
import security.Finite

/-! # What counts as training?

One fixed circuit takes a starting checkpoint and training text and returns
a model. The experiment tests that model on separate text. We count the
starts on which the circuit meets the target. The test can also express
tasks with different inputs or a different output predicate.

1. `learns` is the general definition. `Enwik8.reaches` sets the target.
2. `prohibited` adds a resource budget. `lowerBound` states a cost conjecture.
3. `Training.Hardness` states the joint operand assumption.
4. `Enwik8.Study.conjecture` fixes the all-operand trial parameters.
   The assumption is independent of the definition of success.
-/
set_option autoImplicit false
namespace Verity.Learning
variable {W Model U : Type}

/-- Training success. Fix the starts, the test of the returned model and the
    required number of successes. Run the same learner on every start.
    Repetitions give a start more weight. The learner's input wiring decides
    what it can see. No cost, architecture or verifier enters this test. -/
def learns (starts : List W) (quality : W → Model → Prop)
    (required : Nat) (produce : W → Model) : Prop :=
  required ≤ hits starts (fun w => quality w (produce w))

/-- The enwik8 experiment. A checkpoint worth E units of unconstrained
    pre-training compute has a +10% target at 1.1 E, regardless of its cost.
    The sweeps in calibration/learning estimate the largest passing loss in
    millionths of a bit per byte for each start, gain and fit. A missing
    threshold cannot certify a hit. The same circuit must pass each estimate,
    but the seven successful starts may differ. -/
def Enwik8.reaches (starts : Fin 8 → W) (loss : W → Model → Nat)
    (limit : Nat → Fin 10 → W → Option Nat) (gainPct : Nat) (train : W → Model) : Prop :=
  ∀ i : Fin 10, learns (List.finRange 8)
    (fun j model => ∃ threshold, limit gainPct i (starts j) = some threshold ∧
      loss (starts j) model ≤ threshold)
    7 (train ∘ starts)

/-- The prohibited class adds a resource condition to task success. -/
def prohibited (runs : List W) (quality : W → Model → Prop)
    (required : Nat) (within : Prop) (produce : W → Model) : Prop :=
  within ∧ learns runs quality required produce

/-- A proposed lower bound on G_T(φ). Empty classes satisfy every
    lower bound. An example meeting the task is separate evidence. -/
def lowerBound (task : U → Prop) (size : U → Nat) (shape : U → Prop) (G : Nat) :=
  ∀ a, task a → shape a → G ≤ size a

/-- If the target costs more than the budget under the enforced constraint,
    a candidate satisfying that constraint cannot belong to 𝒞₋. The dataset
    population need not coincide with the verifier's random trials. -/
theorem lowerBound.excludes {datasets : List W} {quality : W → Model → Prop}
    {required budget floor : Nat} {produce : U → W → Model} {cost : U → Nat}
    {constraint : U → Prop}
    (estimate : lowerBound
      (fun u => learns datasets quality required (produce u))
      cost constraint floor) (gap : budget < floor)
    {u : U} (enforced : constraint u) :
    ¬prohibited datasets quality required (cost u ≤ budget) (produce u) :=
  fun h => Nat.not_le_of_gt gap (Nat.le_trans (estimate u h.2 enforced) h.1)

end Verity.Learning

namespace Verity.Learning.Training
open Complexity PoUW
section
variable {Op : Nat → Type} {Run T : Type} (d : CircuitDescription Op)

abbrev Words := List (List d.Gate)

def bits (U : Words d) := U.flatten.eraseDups

/-- Each gate of a MAC carries that MAC's operand list. Other gates carry [].
    A gate contributes at most once even when several operands match. -/
def touches (ports : d.Gate → Words d) (U : Words d) (g : d.Gate) : Bool :=
  (ports g).any fun u => U.contains u

end
variable {Op : Nat → Type} {Run T : Type}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop)
  (X : Run → T → Bool) (d : CircuitDescription Op) (x : Run → d.Trace)

/-- E selects the reconstruction domain. X includes the prior and training data.
    A rate p/q is encoded by cross multiplication, with q positive. -/
def Joint (c p q : Nat) (U : Words d) : Prop :=
  ∀ S : Words d, S ⊆ U →
    p * (bits d S).length ≤
      q * K eval E X (fun w => d.evaluate eval (x w) ∘ (bits d S).get) c

/-- The study fixes pass and the reconstruction domain E. Only the one budget
    consumed by the application is needed from the joint hardness curve. -/
def Hardness (ports : d.Gate → Words d) (c p q G : Nat) (pass : Prop) : Prop :=
  pass → ∃ U : Words d, U ⊆ (gates d).flatMap ports ∧
    G ≤ ((gates d).filter (touches d ports U)).length ∧ Joint eval E X d x c p q U

end Verity.Learning.Training

/-! The enwik8 trial. Fix one Boolean basis, the programs and their input
    wiring before scoring. The caller supplies the numerical implementation,
    faithful MAC annotation, starts and thresholds. No global axiom asserts
    that the task is hard. See calibration/learning for the protocol. -/
namespace Verity.Learning.Enwik8
open Training
variable {Op : Nat → Type} {A W I : Type} {n : Nat}

/-- A indexes precommitted continuation programs, W all allowed inputs.
    Each circuit reads constants and free bits, and returns one fixed-size
    predictor. Each limit is an inclusive micro-bpb threshold at the requested
    gain percentage, or none outside calibration support. -/
structure Study (Op : Nat → Type) (A W I : Type) (n : Nat) where
  eval : ∀ {a}, Op a → (Fin a → Bool) → Bool
  free : W → I → Bool
  code : A → CircuitDescription Op
  feed : ∀ a, (code a).Gate → Bool ⊕ I
  read : ∀ a, Fin n → (code a).Gate
  /-- For each gate implementing a forward projection MAC, its three
      operand words (weight, activation and running sum). Empty elsewhere. -/
  ports : ∀ a, (code a).Gate → Words (code a)
  starts : Fin 8 → W
  loss : W → (Fin n → Bool) → Nat
  limit : Nat → Fin 10 → W → Option Nat

namespace Study
variable (s : Study Op A W I n)

def given (w : W) := Sum.elim (id : Bool → Bool) (s.free w)

def inputs (a : A) (w : W) : (s.code a).Trace := s.given w ∘ s.feed a

def trace (a : A) (w : W) := (s.code a).evaluate s.eval (s.inputs a w)

def train (a : A) (w : W) : Fin n → Bool := s.trace a w ∘ s.read a

def passes (a : A) : Prop := reaches s.starts s.loss s.limit 10 (s.train a)

/-- Reference projection work. Six layers with twelve square matrices'
    worth of products each, plus one tied output head at width 256.
    Price the 16 forward batches at 12,615 gates per MAC. -/
def referenceGates : Nat := 16 * 64 * 256 * 73 * 256^2 * 12615

def floor : Nat := (referenceGates + 99) / 100
def budget : Nat := 536700000000000

/-- Trial at β = 1/2. Each passing circuit has some collection touching
    at least the floor. Every subset costs at least half its distinct source
    bits to recover at this budget. Reconstruction is exact on all allowed
    inputs, including those outside the eight confirmation starts. -/
def conjecture : Prop :=
  ∀ a, Hardness s.eval (fun _ => True) s.given (s.code a) (s.inputs a)
    (s.ports a) budget 1 2 floor (s.passes a)

end Study
end Verity.Learning.Enwik8
