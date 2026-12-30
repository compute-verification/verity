module

public import security.Definitions.Causality
public import verity.circuits.Description
public import verity.protocols.Message

/-! X ⟶[eval, E, c, k] Y recovers Y from X with at most c computed
    gates and k extra bits per run. One circuit serves the whole family E. -/

@[expose] public section
set_option autoImplicit false
namespace Verity
open CircuitDescription

section
variable {Op : Nat → Type} {Run Index Output : Type}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- Conditional circuit complexity on a set of runs. The circuit, its input
    wires and the choice of outputs are fixed throughout the set. Each
    input wire carries a named bit available under the comparison model. -/
def fits (E : Run → Prop) (available : Run → Index → Bool) (y : Run → Output → Bool)
    (budget : Nat) : Prop :=
  ∃ q : CircuitDescription Op, q.computedGates.length ≤ budget ∧
    ∃ (feed : q.Gate → Index) (read : Output → q.Gate),
      ∀ w, E w → evaluate q eval (available w ∘ feed) ∘ read = y w

end

namespace Complexity

def joint {W I J : Type} (x : W → I → Bool) (r : W → J → Bool) (w : W) :=
  Sum.elim (x w) (r w)

variable {Op : Nat → Type} {Run I J L O : Type} {c r k a p n m : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop)
  {X : Run → I → Bool} {Y : Run → J → Bool} {Z : Run → L → Bool}

/-- One auxiliary string per value of `prior`, shared by all continuations.
    Only the circuit receiving that string and X is charged for gates. -/
def Prepared {H : Type} (prior : Run → H) (X : Run → I → Bool)
    (Y : Run → J → Bool) (work bits : Nat) : Prop :=
  ∃ z : H → Bits bits, fits eval E (joint (z ∘ prior) X) Y work

/-- Extra bits can be arbitrary functions of the run. Only the decoder
    gets a gate budget here. The block theorem charges actual imports. -/
def Possible (X : Run → I → Bool) (Y : Run → J → Bool) (work bits : Nat) : Prop :=
  ∃ message : Run → Fin bits → Bool, fits eval E (joint X message) Y work

end Complexity

/-- Explicit run family. X lists exactly the wires available at no cost. -/
scoped notation:50 X:51 " ⟶[" e ", " E ", " c ", " k "] " Y:51 =>
  Complexity.Possible e E X Y c k

/-- With no advice the supplied wires feed the circuit directly.
    The no_message theorem identifies this with the zero-bit budget. -/
scoped notation:50 X:51 " ⟶[" e ", " E ", " c "] " Y:51 => fits e E X Y c

scoped notation:50 X:51 " ↛[" e ", " E ", " c ", " k "] " Y:51 =>
  ¬ Complexity.Possible e E X Y c k

/-- Include both Boolean constants only when the model grants them. -/
def withConstants {W I : Type} (X : W → I → Bool) (w : W) :=
  Sum.elim (id : Bool → Bool) (X w)

end Verity
