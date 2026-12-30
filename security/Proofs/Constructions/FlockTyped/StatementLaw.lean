import Proofs.Constructions.FlockTyped.StatementRows
import Proofs.Constructions.FlockTyped.StatementLayout
import constructions.FlockTyped.Session

/-! The constraints of a circuit statement are the statement: the table of an opening satisfies them where the opening
satisfies the relation (`encode_correct`), and the opening read off a satisfying table satisfies the relation
(`decode_correct`). Neither takes a hypothesis on the statement or on the commitment beyond its circuit, whose
`computes` says that it computes the commitment. A collision is no concern here: the relation is about the commitment
in the table. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit)

/-- A block's bits, by column. -/
def blockBits {least : ℕ} (z : Table (constraints C s least)) (o : Fin (2 ^ (least - blockLog C s))) (c : ℕ) : Bool :=
  z o ⟨c % 2 ^ blockLog C s, Nat.mod_lt _ (Nat.two_pow_pos _)⟩

/-- **What satisfying the constraints says**: in every block the pin is one, every row holds, and every port's digest
    columns hold the statement's commitment. -/
theorem satisfies_iff {least : ℕ} (z : Table (constraints C s least)) : Satisfies (constraints C s least) z ↔
    ∀ o, blockBits C s z o 0 = true ∧
      (∀ c < 2 ^ blockLog C s, RowHolds (blockBits C s z o) (row C s (portSizes C s) c) c) ∧
      ∀ (p : Fin s.ports.length) (i : Fin width), blockBits C s z o (digestColumn width p i) = (s.ports.get p).2 i := by
  have rows (o) (c : Fin (2 ^ blockLog C s)) :
      (apply (constraints C s least).A (z o) c && apply (constraints C s least).B (z o) c) = z o c ↔
        RowHolds (blockBits C s z o) (row C s (portSizes C s) c) c := by
    have here : blockBits C s z o c = z o c := congrArg (z o) (Fin.ext (Nat.mod_eq_of_lt c.isLt))
    have a : apply (constraints C s least).A (z o) c =
        parity ((row C s (portSizes C s) c).1.map (blockBits C s z o)) :=
      (apply_row _ (z o) c).trans (congrArg parity List.map_map)
    have b : apply (constraints C s least).B (z o) c =
        parity ((row C s (portSizes C s) c).2.map (blockBits C s z o)) :=
      (apply_row _ (z o) c).trans (congrArg parity List.map_map)
    rw [RowHolds, here, a, b]
  have inBlock (o) (c : ℕ) (hc : c < 2 ^ blockLog C s) : blockBits C s z o c = z o ⟨c, hc⟩ :=
    congrArg (z o) (Fin.ext (Nat.mod_eq_of_lt hc))
  constructor
  · rintro ⟨hrows, pin, regions⟩ o
    refine ⟨pin o, fun c hc => (rows o ⟨c, hc⟩).mp (hrows o ⟨c, hc⟩), fun p i => ?_⟩
    let R := digestRegion (least - blockLog C s) (digestLog_le C s) C.narrow p (s.ports.get p).2
    have small := i.isLt.trans_le width_le
    let j : Fin (2 ^ R.free.length) := ⟨i, small.trans_eq (congrArg (2 ^ ·) (digestRegion_length ..).symm)⟩
    have bound := digestColumn_bound C s p.isLt small
    have here := digestRegion_at _ _ _ _ (R.pos j) j bound (R.pos_at j)
    have holds := regions R (List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩) o (R.pos j) j (R.pos_at j)
    exact (inBlock o _ bound).trans ((congrArg (z o) (Fin.ext here.2.symm)).trans (holds.trans (dite_eq_left i.isLt)))
  · intro all
    refine ⟨fun o c => (rows o c).mpr ((all o).2.1 c c.isLt), fun o => (all o).1, fun R mem o c i at_ => ?_⟩
    obtain ⟨p, -, rfl⟩ := List.mem_map.mp mem
    have hi : i.val < 2 ^ digestLog width := i.isLt.trans_eq (congrArg (2 ^ ·) (digestRegion_length ..))
    have bound := digestColumn_bound C s p.isLt hi
    have here := (digestRegion_at _ _ _ _ c i bound at_).2
    have value : z o c = blockBits C s z o (digestColumn width p i) := by
      rw [inBlock o _ bound]; exact congrArg (z o) (Fin.ext here)
    rw [value]
    simp only [digestRegion]
    split
    · next h => exact (all o).2.2 p ⟨i, h⟩
    · next h =>
      have zero := (all o).2.1 _ bound
      rw [row, place_pad C s _ p.isLt hi h] at zero
      exact zero.symm

/-- **A satisfying table's opening satisfies the relation.** -/
theorem decode_correct (least : ℕ) (z : Table (constraints C s least)) (holds : Satisfies (constraints C s least) z) :
    Relation D RowOp.eval commit s.toCircuitStatement (decode C s least z) := by
  obtain ⟨one, rows, digests⟩ := (satisfies_iff C s z).mp holds ⟨0, Nat.two_pow_pos _⟩
  set x := blockBits C s z ⟨0, Nat.two_pow_pos _⟩ with hx
  have read (c : ℕ) (hc : c < 2 ^ blockLog C s) :
      (if h : c < 2 ^ blockLog C s then z ⟨0, Nat.two_pow_pos _⟩ ⟨c, h⟩ else false) = x c := by
    rw [dite_eq_left hc]; exact congrArg (z _) (Fin.ext (Nat.mod_eq_of_lt hc).symm)
  have trace : (decode C s least z).1 = fun g => x (gateColumn s g) := funext fun g => read _ (gateColumn_lt C s g)
  refine ⟨fun g claimed => ?_, fun p => ?_⟩
  · have := rows _ (gateColumn_lt C s g)
    rw [row, place_gate] at this
    dsimp only at this
    split at this
    · show D.correctAt RowOp.eval (decode C s least z).1 g
      rw [trace]
      exact (gateRow_holds D x one (gatesAt s + ·) g).mp this
    · next no _ => exact absurd claimed no
  · set n := (s.ports.get p).1.gates.length
    set slot := (s.ports.get p).1.slot
    have fits := C.fits slot n
    funext i
    refine (C.computes slot n _ _ (fun g => x (portColumn s (portSizes C s) p g)) (fun g => ?_) (fun j => ?_)
      (fun j => ?_) i).symm.trans ?_
    · by_cases own : n ≤ g.val
      · have := rows _ (portColumn_lt C s p g)
        rw [row, place_own C s p g own] at this
        exact (gateRow_holds (portCircuit C s p) x one (portColumn s (portSizes C s) p) g).mp this
      · have input := C.inputs slot n g (by omega)
        unfold CircuitDescription.correctAt
        unfold CircuitDescription.computed at input
        split at input
        · trivial
        · cases input
    · show x (portColumn s _ p j) = (decode C s least z).1 _
      rw [trace, portColumn_message]
    · have := portColumn_lt C s p ⟨n + j, by show n + j.val < (C.circuit slot n).size; omega⟩
      exact ((dite_eq_left p.isLt).trans (read _ this)).symm
    · have small := i.isLt.trans_le width_le
      have := rows _ (digestColumn_bound C s p.isLt small)
      rw [row, place_digest, rowHolds_copy x one] at this
      exact this.trans (digests p i)

/-- **The table of an opening that satisfies the relation satisfies the constraints.** -/
theorem encode_correct (least : ℕ) (a : Opening D (Blind := Bits blindBits))
    (holds : Relation D RowOp.eval commit s.toCircuitStatement a) :
    Satisfies (constraints C s least) (encode C s least a) := by
  obtain ⟨gates, opens⟩ := holds
  refine (satisfies_iff C s _).mpr fun o => ?_
  set x := blockBits C s (encode C s least a) o
  set v := value C s (portSizes C s) a (Array.ofFn (portValues C s a)) with hv
  have read (c : ℕ) (hc : c < 2 ^ blockLog C s) : x c = v c := by
    simp [x, v, blockBits, encode, block, tableOf, Nat.mod_eq_of_lt hc, hc]
  have gate (g : D.Gate) : x (gateColumn s g) = a.1 g := by
    rw [read _ (gateColumn_lt C s g), hv, value, place_gate]
  have digest (p : Fin s.ports.length) (i : Fin width) : x (digestColumn width p i) = (s.ports.get p).2 i := by
    rw [read _ (digestColumn_bound C s p.isLt (i.isLt.trans_le width_le)), hv, value, place_digest]
  have one : x 0 = true := by rw [read 0 (Nat.two_pow_pos _), hv, value, place_zero]
  have port (p : Fin s.ports.length) (g : (portCircuit C s p).Gate) :
      x (portColumn s (portSizes C s) p g) = (portValues C s a p).getD g false := by
    by_cases own : (s.ports.get p).1.gates.length ≤ g.val
    · rw [read _ (portColumn_lt C s p g), hv, value, place_own C s p g own]
      simp
    · have message := portColumn_message s (portSizes C s) p ⟨g, not_le.mp own⟩
      refine (congrArg x message).trans ((gate _).trans (Eq.symm ?_))
      refine (run_input (portCircuit C s p) _ g (C.inputs _ _ g (by omega))).trans ?_
      exact (dite_eq_left (by simpa using not_le.mp own)).trans (by simp)
  have commits (p : Fin s.ports.length) (i : Fin width) :
      (portValues C s a p).getD (C.digest (s.ports.get p).1.slot (s.ports.get p).1.gates.length i) false =
        (s.ports.get p).2 i := by
    have fits := C.fits (s.ports.get p).1.slot (s.ports.get p).1.gates.length
    rw [← opens p]
    refine C.computes _ _ _ _ (fun g => (portValues C s a p).getD g false) (run_correct _ _) (fun j => ?_) (fun j => ?_) i
    · refine (run_input (portCircuit C s p) _ ⟨j, by show _ < (C.circuit _ _).size; omega⟩ (C.inputs _ _ _ ?_)).trans ?_
      · show j.val < _; omega
      · simp [Port.read]
    · refine (run_input (portCircuit C s p) _ ⟨_ + j, by show _ < (C.circuit _ _).size; omega⟩ (C.inputs _ _ _ ?_)).trans ?_
      · show _ + j.val < _; omega
      · simp
  refine ⟨one, fun c hc => ?_, digest⟩
  rw [row]
  cases at_ : place C s (portSizes C s) c with
  | pin =>
    have : x c = true := by rw [read c hc, hv, value, at_]
    exact (rowHolds_copy x one c 0).mpr (one.trans this.symm)
  | zero =>
    have : x c = false := by rw [read c hc, hv, value, at_]
    exact this.symm
  | mask => exact (rowHolds_copy x one _ _).mpr rfl
  | digest p i =>
    refine (rowHolds_copy x one _ _).mpr ?_
    rw [of_place_digest C s at_, digest]
    exact (port p _).trans (commits p i)
  | gate g =>
    dsimp only
    split
    · next claimed _ =>
      rw [of_place_gate C s at_]
      refine (gateRow_holds D x one (gatesAt s + ·) g).mpr ?_
      rw [show (fun g : D.Gate => x (gatesAt s + g)) = a.1 from funext gate]
      exact gates g claimed
    · exact (rowHolds_copy x one _ _).mpr rfl
  | own p g =>
    rw [(of_place_own C s at_).2]
    refine (gateRow_holds (portCircuit C s p) x one (portColumn s (portSizes C s) p) g).mpr ?_
    rw [show (fun g : (portCircuit C s p).Gate => x (portColumn s (portSizes C s) p g)) = _ from funext (port p)]
    exact run_correct _ _ g

/-! ## The two laws in the top screen's forms -/

/-- Core's statement with the classical decision of its claims. -/
noncomputable def classical (s : CircuitStatement D commit) : DecidedStatement D commit := ⟨s, Classical.decPred _⟩

/-- `EncodeCorrect` for every one of Core's statements, at constraints no program computes. -/
theorem encode_correct_classical (least : ℕ) : EncodeCorrect D RowOp.eval commit (fun s => constraints C (classical s) least)
    (fun s => encode C (classical s) least) := fun s => encode_correct C (classical s) least

/-- `DecodeCorrect` for every one of Core's statements, at constraints no program computes. -/
theorem decode_correct_classical (least : ℕ) : DecodeCorrect D RowOp.eval commit (fun s => constraints C (classical s) least)
    (fun s => decode C (classical s) least) := fun s => decode_correct C (classical s) least

end Constructions.FlockTyped
