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
* `Published`: on every satisfying witness the digest gates carry the statement's commitments;
  `published_of_regions` derives it from public regions.

`holds_of_satisfies`: on a layout with these facts, every witness satisfying the table's statement
gives a witness of the circuit statement: the circuit evaluated on the committed values, which follows
every gate, and whose ports open to the published commitments. `holds_of_committed` is the same from
`Committed`, the event the knowledge theorem bounds.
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
def PortGates.blind (Q : PortGates C Blind width) (τ : Fin C.N → Bool) (i : Fin Q.ports.length) : Blind :=
  Q.blindOf fun k => τ (Q.salt i k)

/-- **The circuit computes the commitments**: in every trace that follows the circuit, each port's
digest gates hold the commitment, at the port's slot, of the port's gates under the blind its salt
gates hold. For hm96 rows under frame-v3-sha512 this is the deployed premise `HmRowComputes`. -/
def CommitComputed (Q : PortGates C Blind width) (commit : Security.Commitment Blind width) : Prop :=
  ∀ τ : Fin C.N → Bool, (∀ g, (C.op g).isInput = false → τ g = (C.op g).apply τ) →
    ∀ i, (fun k => τ (Q.digest i k)) = commit (Q.ports.get i).1.slot ((Q.ports.get i).1.read τ) (Q.blind τ i)

/-- **The digest gates carry the statement's commitments** on every satisfying witness. -/
def Published (L : Layout S P) (Q : PortGates C Blind width) : Prop :=
  ∀ z : Witness S.m, S.Satisfies z → ∀ i k, bit (z (L.pos (Q.digest i k))) = (Q.ports.get i).2 k

/-- `Published` from the statement's public regions: each digest gate's position is a region bit whose
public value is the commitment's bit. -/
theorem published_of_regions (L : Layout S P) (Q : PortGates C Blind width)
    (h : ∀ i k, ∃ R ∈ S.regions, ∃ (o : Fin (2 ^ S.nbl)) (j : ℕ) (_ : j < 2 ^ R.free.length)
      (hj : R.inBlock j < 2 ^ S.kLog),
      L.pos (Q.digest i k) = S.addr o ⟨R.inBlock j, hj⟩ ∧ R.bits o j = if (Q.ports.get i).2 k then 1 else 0) :
    Published L Q := by
  intro z hz i k
  obtain ⟨R, hR, o, j, hjl, hj, hpos, hbits⟩ := h i k
  have hv := hz.2.2 R hR o j hjl hj
  simp only [Statement.block] at hv
  rw [hpos, hv, hbits]
  cases (Q.ports.get i).2 k <;> decide

/-- **The circuit statement a layout proves**: the whole circuit claimed, the ports in order. -/
noncomputable def statement (Q : PortGates C Blind width) (commit : Security.Commitment Blind width) :
    Security.CircuitStatement (toDescription C) commit where
  inside _ := True
  ports := Q.ports

/-- **The witness a table's witness gives**: the circuit evaluated on its committed values, with the
blinds its salt gates hold. -/
noncomputable def witness (L : Layout S P) (Q : PortGates C Blind width) (commit : Security.Commitment Blind width)
    (z : Witness S.m) : (statement Q commit).Witness where
  trace := L.trace z
  blind := Q.blind (L.trace z)

/-- **The reduction.** On a layout whose digest gates are committed outputs, if the circuit computes the
commitments and the statement publishes them, every witness satisfying the table's statement gives a
witness of the circuit statement. -/
theorem holds_of_satisfies (L : Layout S P) (Q : PortGates C Blind width) (commit : Security.Commitment Blind width)
    (hC : CommitComputed Q commit) (hpub : Published L Q) (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    {z : Witness S.m} (hz : S.Satisfies z) :
    (statement Q commit).Holds BoolOp.eval (witness L Q commit z) := by
  refine ⟨fun g _ => (correctAt_iff C _ g).2 (L.trace_follows z g), fun i => ?_⟩
  have h := congrFun (hC (L.trace z) (L.trace_follows z) i)
  funext k
  show commit (Q.ports.get i).1.slot ((Q.ports.get i).1.read (L.trace z)) (Q.blind (L.trace z) i) k = _
  rw [← h k, ← L.committed_eq hz _ (P.mem_committed_of_output (hout i k))]
  exact hpub z hz i k

variable {F K : Type} [Field F] [Field K]

/-- **The reduction from the knowledge theorem's event**: a committed table holds a message within the
level-0 radius whose packed witness gives a witness of the circuit statement. -/
theorem holds_of_committed (A : Arith F K) (sch : Accounting.Schedule) (T : Oracle F) (L : Layout S P)
    (Q : PortGates C Blind width) (commit : Security.Commitment Blind width) (hC : CommitComputed Q commit)
    (hpub : Published L Q) (hout : ∀ i k, Q.digest i k ∈ C.outputs) (h : Committed A S sch T) :
    ∃ M ∈ closeMsgs A sch T, S.Satisfies (wit A S sch M) ∧
      (statement Q commit).Holds BoolOp.eval (witness L Q commit (wit A S sch M)) := by
  obtain ⟨M, hclose, hsat⟩ := h
  exact ⟨M, hclose, hsat, holds_of_satisfies L Q commit hC hpub hout hsat⟩

end FlockChain
