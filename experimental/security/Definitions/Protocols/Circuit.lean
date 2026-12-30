module

public import verity.protocols.Message
public import verity.circuits.Description

/-! The relation of an argument for one circuit against commitments.
    The statement fixes the circuit, the gates whose equations are claimed,
    the commitment and, in order, each committed tuple of gates with its
    commitment. A witness is one trace with an opening for every tuple.
    Registration, sampling, workload identity and resource thresholds
    belong to the protocols that call the argument. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security
variable {Op : Nat → Type} {Blind : Type} {width : Nat}

/-- Commit to a tuple of bits at a slot with private randomness. The
    construction chooses the randomness and the width. The relation keeps
    the function, and its witnesses keep the randomness, so that two
    witnesses disagreeing on a port are a collision as data. Proofs that
    compose statements read it through `Entry.opens` and Core's `Binding`. -/
abbrev Commitment (Blind : Type) (width : Nat) :=
  Nat → {n : Nat} → Bits n → Blind → Bits width

/-- Gates committed together as one value at one slot, in this order. -/
structure Port (G : Type) where
  slot : Nat
  gates : List G

def Port.read {G : Type} (p : Port G) (t : G → Bool) : Bits p.gates.length :=
  fun i => t (p.gates.get i)

/-- A port with its commitment, as a statement lists it. -/
abbrev Entry (G : Type) (width : Nat) := Port G × Bits width

/-- Ordered ports, each with its commitment. -/
abbrev Ports (G : Type) (width : Nat) := List (Entry G width)

/-- The public statement about circuit D under one commitment: the gates
    whose equations are claimed, and the input and output ports in the
    order the parent declared them. A reordered list, another circuit or
    another commitment is a different statement. -/
structure CircuitStatement (D : CircuitDescription Op) (commit : Commitment Blind width) where
  inside : D.Gate → Prop
  ports : Ports D.Gate width

namespace CircuitStatement
variable {D : CircuitDescription Op} {commit : Commitment Blind width} (s : CircuitStatement D commit)

structure Witness where
  trace : D.Trace
  blind : Fin s.ports.length → Blind

/-- Every claimed gate follows its wires in one trace, and every port's
    commitment opens to that trace's values. -/
def Holds (eval : ∀ {n}, Op n → Bits n → Bool) (w : s.Witness) : Prop :=
  (∀ g, s.inside g → D.correctAt eval w.trace g) ∧
  ∀ i : Fin s.ports.length,
    commit (s.ports.get i).1.slot ((s.ports.get i).1.read w.trace) (w.blind i) = (s.ports.get i).2

/-- The witness reads every port as the reference assignment does. A
    caller relating several proofs fixes the reference before the
    challenge that selects them. -/
def Reads (w : s.Witness) (reference : D.Trace) : Prop :=
  ∀ i : Fin s.ports.length, (s.ports.get i).1.read w.trace = (s.ports.get i).1.read reference

end CircuitStatement

/-- The opening relation a commitment induces on entries: under some
    randomness, the entry's commitment at its slot opens to a tuple of
    some size. It is the `opens` that `Verity.Commitment.Binding` reads. -/
def Entry.opens {G : Type} (commit : Commitment Blind width) (e : Entry G width) (v : (n : Nat) × Bits n) : Prop :=
  ∃ r, commit e.1.slot v.2 r = e.2

/-- Two different values with one commitment, as data. A hash commitment
    always has collisions, so binding is never assumed. A proof that
    relies on it exhibits the finder that would produce this value. -/
structure Collision (commit : Commitment Blind width) where
  slot : Nat
  size : Nat
  left : Bits size
  right : Bits size
  blindLeft : Blind
  blindRight : Blind
  differ : left ≠ right
  same : commit slot left blindLeft = commit slot right blindRight

end Verity.Security
