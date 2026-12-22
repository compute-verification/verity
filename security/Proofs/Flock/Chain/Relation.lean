import Proofs.Flock.Soundness.Lowering
import Definitions.Flock.Defs
import Proofs.Spot.Sampling.Circuit
import Proofs.Flock.Chain.Circuit
import security.Definitions.Protocols.Circuit

/-!
# What plain Flock proves, as the relation of an argument for one circuit

Flock proves one block R1CS over GF(2) with public regions (`Model.Statement.Satisfies`), and its
knowledge theorem extracts a message near the committed level-0 table that packs a satisfying witness
(`Committed`). This module carries that to `Verity.Security.CircuitStatement.Holds`.

* `Layout`: where a table's statement holds a partitioned Boolean circuit. Every unit's rows are placed
  in a block (`UnitPlace`, the lowering's placement), every gate has a witness position (`pos`), and
  each unit's placed columns read, on every satisfying witness, the value at the position of each of
  the unit's committed inputs and outputs (`coherent`).
* `PortGates`: the statement's committed tuples in declared order, each with the gates that compute its
  commitment (`digest`) and the gates that hold its blind (`salt`).
* `CommitComputed`: in every trace that follows the circuit, the digest gates of each port hold the
  commitment of that port's gates under its salt. For hm96 rows this is the deployed `HmRowComputes`.
* `Published`: on every satisfying witness the digest gates carry the statement's commitments.
* `Lowered S P commit`: a layout and its committed tuples with these two facts, the digest gates outputs of
  the circuit.

`Lowered.holds`: every witness satisfying the table's statement gives a witness of the circuit statement
(`Lowered.statement`): the circuit evaluated on the committed values, which follows every gate, and whose
ports open to the published commitments.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model Spot.Sampling Verity

variable {C : Boolean.Circuit} {n : ℕ} {P : Partition C n} {S : Statement}

/-- **Where a table's statement holds a partitioned circuit.** -/
structure Layout (S : Statement) (P : Partition C n) where
  place : (u : Fin n) → UnitPlace P S u
  pos : Fin C.N → Fin (2 ^ S.m)
  coherent : ∀ u, ∀ g ∈ P.io u, ∀ z : Witness S.m, S.Satisfies z → (place u).decode z g = bit (z (pos g))

namespace Layout

variable (L : Layout S P)

/-- The committed values a witness gives: each gate's bit at its position. -/
def transcript (z : Witness S.m) : Fin C.N → Bool := fun g => bit (z (L.pos g))

/-- The circuit evaluated on the witness's values at its input gates. -/
def trace (z : Witness S.m) : Fin C.N → Bool := C.eval (L.transcript z)

theorem trace_follows (z : Witness S.m) (g : Fin C.N) (h : (C.op g).isInput = false) :
    L.trace z g = (C.op g).apply (L.trace z) :=
  C.eval_op _ h

/-- **Every unit is correct on a satisfying witness's committed values**: the lowering for each placed
unit, carried to the shared transcript by `coherent`. -/
theorem unit_correct {z : Witness S.m} (hz : S.Satisfies z) (u : Fin n) : P.Correct (L.transcript z) u :=
  P.correct_congr (fun g hg => (L.coherent u g hg z hz).symm) ((L.place u).correct hz)

/-- **The committed values are the circuit's evaluation** on a satisfying witness. -/
theorem committed_eq {z : Witness S.m} (hz : S.Satisfies z) :
    ∀ g ∈ P.committed, L.transcript z g = L.trace z g := by
  classical
  refine P.compose (L.transcript z) (L.transcript z) (fun _ _ => rfl) ?_
  ext u
  simp [P.mem_incorrect, L.unit_correct hz u]

end Layout

/-- **The committed tuples**, in the order the parent declared them, each with the gates that compute
its commitment and the gates that hold its blind. -/
structure PortGates (C : Boolean.Circuit) (Blind : Type) (width : ℕ) where
  ports : Security.Ports (Fin C.N) width
  digest : Fin ports.length → Fin width → Fin C.N
  saltLen : ℕ
  salt : Fin ports.length → Fin saltLen → Fin C.N
  blindOf : (Fin saltLen → Bool) → Blind

variable {Blind : Type} {width : ℕ}

/-- The blind a trace holds for port `i`. -/
def PortGates.blind (portGates : PortGates C Blind width) (τ : Fin C.N → Bool)
    (i : Fin portGates.ports.length) : Blind :=
  portGates.blindOf fun k => τ (portGates.salt i k)

/-- **The circuit computes the commitments**: in every trace that follows the circuit, each port's
digest gates hold the commitment, at the port's slot, of the port's gates under the blind its salt
gates hold. For hm96 rows under frame-v3-sha512 this is the deployed premise `HmRowComputes`. -/
def CommitComputed (portGates : PortGates C Blind width) (commit : Security.Commitment Blind width) : Prop :=
  ∀ τ : Fin C.N → Bool, (∀ g, (C.op g).isInput = false → τ g = (C.op g).apply τ) →
    ∀ i, (fun k => τ (portGates.digest i k)) =
      commit (portGates.ports.get i).1.slot ((portGates.ports.get i).1.read τ) (portGates.blind τ i)

/-- **The digest gates carry the statement's commitments** on every satisfying witness. -/
def Published (layout : Layout S P) (portGates : PortGates C Blind width) : Prop :=
  ∀ z : Witness S.m, S.Satisfies z → ∀ i k,
    bit (z (layout.pos (portGates.digest i k))) = (portGates.ports.get i).2 k

/-- **A partitioned circuit lowered into a table's statement**, its committed tuples under `commit`: the
circuit computes the commitments, the statement publishes them, and their digest gates are outputs. -/
structure Lowered (S : Statement) (P : Partition C n) (commit : Security.Commitment Blind width) where
  layout : Layout S P
  portGates : PortGates C Blind width
  computed : CommitComputed portGates commit
  published : Published layout portGates
  outputs : ∀ i k, portGates.digest i k ∈ C.outputs

namespace Lowered

variable {commit : Security.Commitment Blind width} (lowered : Lowered S P commit)

/-- **The circuit statement a lowered circuit proves**: the whole circuit claimed, the ports in order. -/
noncomputable def statement : Security.CircuitStatement (toDescription C) commit where
  inside _ := True
  ports := lowered.portGates.ports

/-- **The witness a table's witness gives**: the circuit evaluated on its committed values, with the
blinds its salt gates hold. -/
noncomputable def witness (z : Witness S.m) : lowered.statement.Witness where
  trace := lowered.layout.trace z
  blind := lowered.portGates.blind (lowered.layout.trace z)

/-- **The reduction.** Every witness satisfying the table's statement gives a witness of the circuit
statement. -/
theorem holds {z : Witness S.m} (hz : S.Satisfies z) : lowered.statement.Holds BoolOp.eval (lowered.witness z) := by
  refine ⟨fun g _ => (correctAt_iff C _ g).2 (lowered.layout.trace_follows z g), fun i => ?_⟩
  have h := congrFun (lowered.computed (lowered.layout.trace z) (lowered.layout.trace_follows z) i)
  funext k
  show commit (lowered.portGates.ports.get i).1.slot ((lowered.portGates.ports.get i).1.read (lowered.layout.trace z))
    (lowered.portGates.blind (lowered.layout.trace z) i) k = _
  rw [← h k, ← lowered.layout.committed_eq hz _ (P.mem_committed_of_output (lowered.outputs i k))]
  exact lowered.published z hz i k

end Lowered

end FlockChain
