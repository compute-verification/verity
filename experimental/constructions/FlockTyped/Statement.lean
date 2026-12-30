import constructions.FlockTyped.Hidden
import security.Definitions.Protocols.Circuit

/-! From a circuit statement to Flock's constraints. A gate is a product of two parities, one row of the constraints.
    A block of the table holds, by column: the pin and each port's digest, one power of two of columns each; the
    circuit's gates; for each port its blind and the gates of the circuit that computes its commitment; and masked
    Flock's mask slot. Every other column is zero, and every block is the same. A free column's row is z_c = z_c·1. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

/-! ## The gates -/

/-- A gate is the constant one, or the product of the parities of its first `a` and of its last `b` wires. -/
inductive RowOp : Nat → Type where
  | one : RowOp 0
  | product (a b : Nat) : RowOp (a + b)

def parity (l : List Bool) : Bool := l.foldl (· ^^ ·) false

def RowOp.eval : ∀ {n : Nat}, RowOp n → Bits n → Bool
  | _, .one, _ => true
  | _, .product a b, x =>
    parity (List.ofFn fun i : Fin a => x (i.castAdd b)) && parity (List.ofFn fun j : Fin b => x (j.natAdd a))

/-- A row of A and the same row of B, as their columns. -/
abbrev Row := List Nat × List Nat

/-- The row that computes an operation on wires at `column`; column 0 is one. -/
def RowOp.row : ∀ {n : Nat}, RowOp n → (Fin n → Nat) → Row
  | _, .one, _ => ([0], [0])
  | _, .product a b, column =>
    (List.ofFn fun i : Fin a => column (i.castAdd b), List.ofFn fun j : Fin b => column (j.natAdd a))

/-- The row of a gate at column `self`, whose wires are at `column`; an input's leaves its bit free. -/
def gateRow {i : Nat} (g : Gate RowOp i) (self : Nat) (column : Fin i → Nat) : Row :=
  match g with
  | .input => ([self], [0])
  | .apply op source => op.row fun j => column (source j)

/-- Gate g's value from the values before it, an input's from x. -/
def gateValue (d : CircuitDescription RowOp) (x : Nat → Bool) (before : Array Bool) (g : d.Gate) : Bool :=
  match d.gate g with
  | .input => x g
  | .apply op source => op.eval fun j => before.getD (source j).val false

/-- Every gate's value in order: `CircuitDescription.evaluate`, each gate computed once. -/
def run (d : CircuitDescription RowOp) (x : Nat → Bool) : Array Bool :=
  Nat.fold d.size (fun i h t => t.push (gateValue d x t ⟨i, h⟩)) #[]

/-! ## The statement, and the commitment's circuit -/

variable {D : CircuitDescription RowOp} {blindBits width : Nat} {commit : Commitment (Bits blindBits) width}

/-- Core's statement with a decision of which gates it claims, which the rows branch on. -/
structure DecidedStatement {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) extends CircuitStatement D commit where
  decides : DecidablePred inside

/-- A circuit for `commit`, by slot and message length: its first gates are inputs, the message's bits then the
    blind's, and on every trace that follows its wires `digest` is the commitment. `fits`, `inputs` and `narrow` are
    conditions on the circuit's shape, `computes` is its correctness; none is cryptographic. -/
structure CommitmentCircuit (commit : Commitment (Bits blindBits) width) where
  circuit : Nat → Nat → CircuitDescription RowOp
  fits : ∀ slot n, n + blindBits ≤ (circuit slot n).size
  inputs : ∀ slot n (g : (circuit slot n).Gate), g.val < n + blindBits → (circuit slot n).computed g = false
  digest : ∀ slot n, Fin width → (circuit slot n).Gate
  computes : ∀ slot n (x : Bits n) (r : Bits blindBits) (t : (circuit slot n).Trace),
    (∀ g, (circuit slot n).correctAt RowOp.eval t g) →
    (∀ i : Fin n, t ⟨i, by have := fits slot n; omega⟩ = x i) →
    (∀ i : Fin blindBits, t ⟨n + i, by have := fits slot n; omega⟩ = r i) → ∀ i, t (digest slot n i) = commit slot x r i
  narrow : width ≤ 2^24

/-! ## The columns -/

/-- The least k with n ≤ 2^k. -/
def logUp (n : Nat) : Nat := if n ≤ 1 then 0 else (n - 1).log2 + 1

/-- log₂ of the columns a digest takes: at least one word of 128 bits, so a region is whole words. -/
def digestLog (width : Nat) : Nat := max 7 (logUp width)

/-- Which part an offset past the start of consecutive parts lies in, and where in it. -/
def locate : List Nat → Nat → Option (Nat × Nat)
  | [], _ => none
  | n :: ns, x => if x < n then some (0, x) else (locate ns (x - n)).map fun (p, j) => (p + 1, j)

variable (C : CommitmentCircuit commit) (s : DecidedStatement D commit)

/-- The commitment's circuit at a port, and the columns of each port's own gates: all but its message. -/
def portCircuit (p : Fin s.ports.length) : CircuitDescription RowOp :=
  C.circuit (s.ports.get p).1.slot (s.ports.get p).1.gates.length
def portSizes : List Nat := s.ports.map fun e => (C.circuit e.1.slot e.1.gates.length).size - e.1.gates.length

/-- The first column of the circuit's gates, and of the ports' own gates. -/
def gatesAt : Nat := 2^digestLog width * (s.ports.length + 1)
def portsAt : Nat := gatesAt s + D.size

/-- log₂ of the mask slot: 64 words a block, the least the deployed masked Flock takes. The repetitions' claims read
    the slot at four points of 128 bits each, so four words is the least that could hide them. -/
def maskLog : Nat := 13

/-- The mask slot: the first aligned 2^`maskLog` columns past every port's gates. -/
def maskSlotAt (sizes : List Nat) : MaskSlot :=
  ⟨2^maskLog * ((portsAt s + sizes.sum + (2^maskLog - 1)) / 2^maskLog), maskLog⟩
def maskSlot : MaskSlot := maskSlotAt s (portSizes C s)

/-- What a column holds. A port's gate is one past its message. -/
inductive Place where
  | pin
  | zero
  | mask
  | digest (p : Fin s.ports.length) (i : Fin width)
  | gate (g : D.Gate)
  | own (p : Fin s.ports.length) (g : (portCircuit C s p).Gate)

/-- What column c holds; `sizes` is `portSizes C s`, computed once for all columns. -/
def place (sizes : List Nat) (c : Nat) : Place C s :=
  if c = 0 then .pin
  else if c < gatesAt s then
    if h : 1 ≤ c / 2^digestLog width ∧ c / 2^digestLog width - 1 < s.ports.length ∧ c % 2^digestLog width < width then
      .digest ⟨_, h.2.1⟩ ⟨_, h.2.2⟩ else .zero
  else if h : c - gatesAt s < D.size then .gate ⟨_, h⟩
  else match locate sizes (c - portsAt s) with
    | none => if (maskSlotAt s sizes).has c then .mask else .zero
    | some (p, j) =>
      if h : p < s.ports.length then
        if h' : (s.ports.get ⟨p, h⟩).1.gates.length + j < (portCircuit C s ⟨p, h⟩).size then .own ⟨p, h⟩ ⟨_, h'⟩ else .zero
      else .zero

def gateColumn (g : D.Gate) : Nat := gatesAt s + g.val

/-- The column of a gate of port p's circuit: a message bit is the circuit's own wire, so no row copies it. -/
def portColumn (sizes : List Nat) (p : Fin s.ports.length) (g : Nat) : Nat :=
  if h : g < (s.ports.get p).1.gates.length then gateColumn s ((s.ports.get p).1.gates.get ⟨g, h⟩)
  else portsAt s + (sizes.take p).sum + (g - (s.ports.get p).1.gates.length)

/-! ## The constraints -/

/-- A claimed gate's row is the gate, an unclaimed one's leaves its bit free; a digest's row copies its gate. -/
def row (sizes : List Nat) (c : Nat) : Row :=
  match place C s sizes c with
  | .pin => ([0], [0])
  | .zero => ([], [])
  | .mask => ([c], [0])
  | .digest p i =>
    let source := portColumn s sizes p (C.digest (s.ports.get p).1.slot (s.ports.get p).1.gates.length i).val
    ([source], [0])
  | .gate g => match s.decides g with
    | .isTrue _ => gateRow (D.gate g) c fun j => gateColumn s (j.castLE (Nat.le_of_lt g.isLt))
    | .isFalse _ => ([c], [0])
  | .own p g => gateRow ((portCircuit C s p).gate g) c fun j => portColumn s sizes p j.val

/-- log₂ of a block's bits: the least that holds every column, and a digest. -/
def blockLog : Nat := max (digestLog width) (logUp ((maskSlot C s).start + 2^maskLog))

theorem digestLog_le : digestLog width ≤ blockLog C s := Nat.le_max_left _ _

theorem logUp_le {n k : Nat} (h : n ≤ 2^k) : logUp n ≤ k := by
  unfold logUp
  split
  · omega
  · exact (Nat.log2_lt (by omega)).mpr (by omega)

/-- Port p's digest, as the statement gives it, in every block. -/
def digestRegion {kLog : Nat} (blocksLog : Nat) (wide : digestLog width ≤ kLog) (narrow : width ≤ 2^24) (p : Nat)
    (digest : Bits width) : Region kLog blocksLog where
  free := (List.finRange (digestLog width)).map (Fin.castLE wide)
  fixed := 2^digestLog width * (p + 1)
  bits _ i := if h : i.val < width then digest ⟨i, h⟩ else false
  distinct := List.Pairwise.map _ (fun _ _ h e => h (Fin.ext (Fin.ext_iff.mp e :))) (List.nodup_finRange _)
  few := by
    rw [List.length_map, List.length_finRange]
    exact Nat.max_le.mpr ⟨by decide, logUp_le narrow⟩

/-- **The constraints**, on 2^`least` bits or the least block that holds the columns. -/
def constraints (least : Nat) : Constraints :=
  let sizes := portSizes C s
  let kLog := blockLog C s
  let column (c : Nat) : Fin (2^kLog) := ⟨c % 2^kLog, Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  { kLog := kLog
    blocksLog := least - kLog
    six := Nat.le_trans (Nat.le_trans (by decide) (Nat.le_max_left 7 _)) (digestLog_le C s)
    rowsA := fun i => (row C s sizes i).1.map column
    rowsB := fun i => (row C s sizes i).2.map column
    pin := column 0
    regions := (List.finRange s.ports.length).map fun p : Fin s.ports.length =>
      digestRegion _ (digestLog_le C s) C.narrow p (s.ports.get p).2 }

/-- The constraints' m, which Flock takes from 22 to 35 and masked Flock from 25. -/
theorem constraints_m (least : Nat) : (constraints C s least).m = max least (blockLog C s) := by
  show least - blockLog C s + blockLog C s = _
  omega

theorem le_constraints_m {least k : Nat} (h : k ≤ least) : k ≤ (constraints C s least).m := by
  rw [constraints_m]; omega

/-! ## The table of an opening, and the opening of a table -/

/-- The values of port p's circuit on the opening. -/
def portValues (a : D.Trace × (Nat → Bits blindBits)) (p : Fin s.ports.length) : Array Bool :=
  let gates := (s.ports.get p).1.gates.toArray
  run (portCircuit C s p) fun g => if h : g < gates.size then a.1 gates[g]
    else if h : g - gates.size < blindBits then a.2 p ⟨_, h⟩ else false

/-- What column c holds of an opening; `values` is `portValues` of each port, computed once for all columns. -/
def value (sizes : List Nat) (a : D.Trace × (Nat → Bits blindBits)) (values : Array (Array Bool)) (c : Nat) : Bool :=
  match place C s sizes c with
  | .pin => true
  | .zero => false
  | .mask => false
  | .digest p i => (s.ports.get p).2 i
  | .gate g => a.1 g
  | .own p g => (values.getD p #[]).getD g false

/-- A table whose blocks are all the given bits. -/
def tableOf (S : Constraints) (bits : Array Bool) : Table S := fun _ c => bits.getD c false

/-- One block of the prover's table, its mask slot zero: masked Flock's prover fills it. -/
def block (a : D.Trace × (Nat → Bits blindBits)) : Array Bool :=
  let sizes := portSizes C s
  let values := Array.ofFn (portValues C s a)
  Array.ofFn fun c : Fin (2^blockLog C s) => value C s sizes a values c

/-- **The prover's table** of an opening. Compiled, a read of it computes `block` again: tabulate before reading. -/
def encode (least : Nat) (a : D.Trace × (Nat → Bits blindBits)) : Table (constraints C s least) := tableOf _ (block C s a)

/-- **The opening** a table holds, read off its first block. -/
def decode (least : Nat) (z : Table (constraints C s least)) : D.Trace × (Nat → Bits blindBits) :=
  let sizes := portSizes C s
  let read (c : Nat) : Bool := if h : c < 2^blockLog C s then z ⟨0, Nat.two_pow_pos _⟩ ⟨c, h⟩ else false
  (fun g => read (gateColumn s g), fun p i => if h : p < s.ports.length then
    read (portColumn s sizes ⟨p, h⟩ ((s.ports.get ⟨p, h⟩).1.gates.length + i)) else false)

end Constructions.FlockTyped
