import verity.Circuit.Basic
import verity.Message.Basic

/-! X ⟶[eval, E, c, k] Y recovers Y from X with at most c computed
    gates and k extra bits per run. One circuit serves the whole family E. -/
set_option autoImplicit false
namespace Verity
open CircuitDescription

def PoUW.gates {Op : Nat → Type} (C : CircuitDescription Op) :=
  (List.finRange C.size).filter C.computed

open PoUW
section
variable {Op : Nat → Type} {Run Index Output : Type}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- Conditional circuit complexity on a set of runs. The circuit, its input
    wires and the choice of outputs are fixed throughout the set. Each
    input wire carries a named bit available under the comparison model. -/
def fits (E : Run → Prop) (available : Run → Index → Bool) (y : Run → Output → Bool)
    (budget : Nat) : Prop :=
  ∃ q : CircuitDescription Op, (gates q).length ≤ budget ∧
    ∃ (feed : q.Gate → Index) (read : Output → q.Gate),
      ∀ w, E w → evaluate q eval (available w ∘ feed) ∘ read = y w

end

namespace Complexity
def joint {W I J : Type} (x : W → I → Bool) (r : W → J → Bool) (w : W) :=
  Sum.elim (x w) (r w)

variable {Op : Nat → Type} {Run I J L O : Type} {c r k a p n m : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop)
  {X : Run → I → Bool} {Y : Run → J → Bool} {Z : Run → L → Bool}

/-- Extra bits can be arbitrary functions of the run. Only the decoder
    gets a gate budget here. The block theorem charges actual imports. -/
def Possible (X : Run → I → Bool) (Y : Run → J → Bool) (work bits : Nat) : Prop :=
  ∃ message : Run → Fin bits → Bool, fits eval E (joint X message) Y work

def Requires (X : Run → I → Bool) (Y : Run → J → Bool) (work price : Nat) : Prop :=
  ∀ bits, Possible eval E X Y work bits → price ≤ bits

/-- Least number of extra bits at a fixed work budget. The optimality
    theorem proves existence by sending the raw tuple. -/
noncomputable def K (X : Run → I → Bool) (Y : Run → Fin n → Bool) (c : Nat) : Nat :=
  Classical.epsilon fun k => Possible eval E X Y c k ∧ Requires eval E X Y c k

end Complexity

namespace Security
variable {Ω H X : Type}
/-- Vary the run. Equal information so far forces equal values.
    The experiment specifies the information available at this point. -/
def FixedBy (past : Ω → H) (value : Ω → X) : Prop :=
  ∀ ⦃u v⦄, past u = past v → value u = value v

end Security

/-- At unlimited cost an arbitrary function on the reachable inputs suffices.
    This also applies to histories and to values without a bit encoding. -/
scoped notation:50 X:51 " ⟶[∞,0] " Y:51 => Security.FixedBy X Y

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
