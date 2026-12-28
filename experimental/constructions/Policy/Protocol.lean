import verity.protocols.Verity
import verity.protocols.policy.Inference

/-! The inference-only policy check: the declaration, the verifier's limits and its check, and the
    protocol as Core's graph `Rounds.policyCheck`.

    The declared circuit is Core's `CircuitDescription` with its registered gates and its division
    into blocks. How a declaration's bits spell one (`read`) is a parameter: the deployed spelling
    belongs to the refinement. Core's language lacks nothing: the graph is one turn of the
    verifier's on its one input. -/
set_option autoImplicit false
namespace Constructions.Policy
open Verity Rounds

/-- The verifier's limits, fixed before the declaration: at most `gamma` operations in a block,
    and at most `num / den` fresh bits for each of them. -/
structure Limits where
  gamma : Nat
  num : Nat
  den : Nat

/-- What a declaration declares: a circuit, the inputs taken as registered, the operations each
    gate is charged as (`cost`), the bits its value holds (`width`), and the division of the gates
    into blocks. One operation a gate and its width a gate are both values of `cost`. -/
structure Declared (Op : Nat → Type) where
  circuit : CircuitDescription Op
  registered : circuit.Gate → Bool
  cost : circuit.Gate → Nat
  width : circuit.Gate → Nat
  blocks : Nat
  blockOf : circuit.Gate → Fin blocks

variable {Op : Nat → Type}

/-- The gates block j computes. -/
def Declared.gates (c : Declared Op) (j : Fin c.blocks) : List c.circuit.Gate :=
  c.circuit.blockGates c.blockOf j

/-- The operations block j is charged: the costs of its gates. -/
def Declared.size (c : Declared Op) (j : Fin c.blocks) : Nat := ((c.gates j).map c.cost).sum

/-- The fresh bits block j reads: the widths of its distinct sources from outside it, registered
    inputs excepted (Core's `chargedSources`). -/
def Declared.fresh (c : Declared Op) (j : Fin c.blocks) : Nat :=
  ((c.circuit.chargedSources c.registered c.blockOf j).map c.width).sum

/-- **The verifier's check.** Every block is charged at most `gamma` operations and reads at most
    `num / den` fresh bits for each of them. A rate with denominator 0 is refused. -/
def check (l : Limits) (c : Declared Op) : Bool :=
  decide (0 < l.den) && (List.finRange c.blocks).all fun j =>
    decide (c.size j ≤ l.gamma) && decide (c.fresh j * l.den ≤ l.num * c.size j)

/-- The test of a declaration: it spells a declared circuit that passes the check. -/
def policy (read : Message → Option (Declared Op)) (l : Limits) (d : Message) : Bool :=
  (read d).any (check l)

/-- **The protocol**: Core's `Rounds.policyCheck` at the test. Its input is the declaration, and
    the verifier takes the one turn. -/
def graph {I : Inputs} (read : Message → Option (Declared Op)) (l : Limits) (v : Party) : Graph I 1 :=
  policyCheck v (policy read l)

end Constructions.Policy
