import verity.circuits.Description
import verity.commitments.Commitment

/-! The relation of an argument for one circuit against commitments.
    The statement fixes the circuit, the gates whose equations are claimed,
    the commitment and, in order, each committed tuple of gates with its
    commitment. A witness is one trace with an opening for every tuple.
    Registration, sampling, workload identity and resource thresholds
    belong to the protocols that call the argument. -/
set_option autoImplicit false
namespace Verity.Security
variable {Op : Nat → Type} {Blind : Type} {width : Nat}

/-- Gates committed together as one value at one slot, in this order. -/
structure Port (G : Type) where
  slot : Nat
  gates : List G

def Port.read {G : Type} (p : Port G) (t : G → Bool) : Bits p.gates.length :=
  fun i => t (p.gates.get i)

/-- The public statement. Input and output ports are listed in the order
    the parent declared them. A reordered list is a different statement. -/
structure CircuitStatement (Op : Nat → Type) (Blind : Type) (width : Nat) where
  circuit : CircuitDescription Op
  inside : circuit.Gate → Prop
  commit : Commitment Blind width
  ports : List (Port circuit.Gate × Bits width)

namespace CircuitStatement
variable (s : CircuitStatement Op Blind width)

structure Witness where
  trace : s.circuit.Trace
  blind : Fin s.ports.length → Blind

/-- Every claimed gate follows its wires in one trace, and every port's
    commitment opens to that trace's values. -/
def Holds (eval : ∀ {n}, Op n → Bits n → Bool) (w : s.Witness) : Prop :=
  (∀ g, s.inside g → s.circuit.correctAt eval w.trace g) ∧
  ∀ i : Fin s.ports.length,
    s.commit (s.ports.get i).1.slot ((s.ports.get i).1.read w.trace) (w.blind i) = (s.ports.get i).2

end CircuitStatement

/-- One commitment opened to two different values. A hash commitment
    binds only where no prover exhibits one, so an argument charges this
    event to its error instead of assuming it away. -/
def Collision (commit : Commitment Blind width) : Prop :=
  ∃ (slot n : Nat) (x y : Bits n) (a b : Blind), x ≠ y ∧ commit slot x a = commit slot y b

end Verity.Security
