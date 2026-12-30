module

public import security.Definitions.Finite
public import verity.protocols.Message

@[expose] public section

set_option autoImplicit false
namespace Verity.Security

/-- At one scheduled challenge, before is absent exactly when the request
    is not reached. Otherwise it records the information already available
    to the prover and the messages already fixed. Count all continuations
    of that history, including subsequent failures. -/
def PublicCoins {Run H : Type} (runs : List Run) (width : Nat)
    (before : Run → Option H) (message : Run → Option (List Bool)) : Prop :=
  ∀ h (r : Bits width),
    hits runs (fun w => before w = some h ∧ message w = some (List.ofFn r)) * 2^width =
    hits runs (fun w => before w = some h)

/-- Compare equally weighted experiments of the same size. Each allowed
    test can distinguish them by at most error outcomes, in either direction.
    Include failures. Divide by the common size to get an advantage. -/
def Close {X : Type} (allowed : (X → Bool) → Prop) (error : Nat) (xs ys : List X) : Prop :=
  xs.length = ys.length ∧ ∀ test, allowed test →
    xs.countP test ≤ ys.countP test + error ∧ ys.countP test ≤ xs.countP test + error

/-- On the original experiment, charge precisely the accepted runs that
    fail to satisfy the next condition. Repetitions retain their weight. -/
def Transfers {W : Type} (runs : List W) (error : Nat) (accept next : W → Prop) :=
  hits runs (fun w => accept w ∧ ¬ next w) ≤ error

/-- Fix one false instance. Scores are win counts on a common denominator.
    The two types range over admissible prover strategies, fixed before
    drawing challenges. Every numerical inner bound transfers. -/
def Preserves {P Q : Type} (inner : P → Nat) (wrapped : Q → Nat) (loss : Nat) :=
  ∀ bound, (∀ p, inner p ≤ bound) → ∀ q, wrapped q ≤ bound + loss

end Verity.Security
