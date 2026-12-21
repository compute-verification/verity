import security.Complexity
import security.Finite

/-! One choice of 𝒞₋. Fix the population, quality test and available prior
    information before varying the data. A bound on the price of learning
    under a structural constraint is a separate empirical hypothesis.

    See [training calibration](../../../calibration/learning/README.md#training-calibration)
    for estimates of the task thresholds, tests of operand hardness and the
    assumptions behind the naive matrix bound. This interface fixes no rates. -/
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

/-- E selects successful runs. X includes the prior and training data.
    A rate p/q is encoded by cross multiplication, with q positive. -/
def Joint (c p q : Nat) (U : Words d) : Prop :=
  ∀ S : Words d, S ⊆ U →
    p * (bits d S).length ≤
      q * K eval E X (fun w => d.evaluate eval (x w) ∘ (bits d S).get) c

/-- The task fixes pass and the successful family E. Only the one budget
    consumed by the application is needed from the joint hardness curve. -/
def Hardness (ports : d.Gate → Words d) (c p q G : Nat) (pass : Prop) : Prop :=
  pass → ∃ U : Words d, U ⊆ (gates d).flatMap ports ∧
    G ≤ ((gates d).filter (touches d ports U)).length ∧ Joint eval E X d x c p q U

end Verity.Learning.Training
