module

public import security.Definitions.Complexity
public import security.Definitions.Finite

/-! # What counts as training?

One learner is evaluated across the chosen starts. The task supplies
the success criterion. The prohibited class also specifies a budget.
Universality compares successful learners within one enforced set.
Joint operand hardness is a separate assumption on tensor circuits.
-/

@[expose] public section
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

/-- Fix the task, gate count, enforced set and tensor circuit class in advance.
    The replacement must pass the same task but may return a different predictor.
    Encode γ = a/b ≥ 1 exactly. This is a conjecture, independent of hardness. -/
structure Universality (task : U → Prop) (size : U → Nat)
    (enforced tensor : U → Prop) (a b : Nat) : Prop where
  positive : 0 < b
  atLeastOne : b ≤ a
  replace : ∀ C, enforced C → task C →
    ∃ C', enforced C' ∧ tensor C' ∧ task C' ∧ b * size C' ≤ a * size C

/-- A proposed lower bound on G_T(φ). Empty classes satisfy every
    lower bound. An example meeting the task is separate evidence. -/
def lowerBound (task : U → Prop) (size : U → Nat) (shape : U → Prop) (G : Nat) :=
  ∀ a, task a → shape a → G ≤ size a

end Verity.Learning

namespace Verity.Learning.Training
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

/-- On the fixed family E, any circuit recovering these operand bits
    from X and k extra bits within c gates must pay the rate p/q. -/
def Joint (c p q : Nat) (U : Words d) : Prop :=
  ∀ S : Words d, S ⊆ U → ∀ k,
    (X ⟶[eval, E, c, k] (fun w => d.evaluate eval (x w) ∘ (bits d S).get)) →
    p * (bits d S).length ≤ q * k

/-- The study fixes pass and the reconstruction domain E. Only the one budget
    consumed by the application is needed from the joint hardness curve. -/
def Hardness (ports : d.Gate → Words d) (c p q G : Nat) (pass : Prop) : Prop :=
  pass → ∃ U : Words d, U ⊆ d.computedGates.flatMap ports ∧
    G ≤ (d.computedGates.filter (touches d ports U)).length ∧ Joint eval E X d x c p q U

end Verity.Learning.Training
