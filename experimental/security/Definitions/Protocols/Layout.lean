module

public import verity.circuits.Partition
public import security.Definitions.Protocols.Circuit

/-! A two-stage layout of a circuit. Every stage-one block has the same
    number of children. A child owns its gates and lists its ports in the
    order of its statement. Each port is one committed in stage one, for
    every block, or one committed in stage two, for the selected block.
    Two children that share a wire list the same port, so they read the
    same commitment. The checks are executable and take one pass over the
    circuit. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security.Sampled

/-- A port of a child's statement, by its index among its block's
    stage-one ports or among its stage-two ports. -/
inductive Ref where
  | one (index : Nat)
  | two (index : Nat)
  deriving DecidableEq, Repr

/-- What the verifier needs to select a child's commitments from the two
    commitment messages. It names no gate. -/
structure PortShape where
  blocks : Nat
  children : Nat
  /-- stage-one ports of one block -/
  ones : Nat
  /-- stage-two ports of one block -/
  twos : Nat
  /-- the ports of each child, in the order of its statement -/
  refs : Fin children → List Ref

/-- Resolve a child's ports in the two stages of its block. -/
def PortShape.read {α : Type} (s : PortShape) (one two : Nat → Option α) (k : Fin s.children) : List α :=
  (s.refs k).filterMap fun
    | .one q => one q
    | .two q => two q

/-- The same from the two commitment messages: entry q of block j is at
    `ones*j + q` of the first, and entry q of the selected block at q of
    the second. -/
def PortShape.select {α : Type} (s : PortShape) (one two : Nat → α) (j : Fin s.blocks) (k : Fin s.children) : List α :=
  s.read (fun q => if q < s.ones then some (one (s.ones*j.val+q)) else none)
    (fun q => if q < s.twos then some (two q) else none) k

theorem PortShape.read_map {α β : Type} (s : PortShape) (f : α → β) (one two : Nat → Option α) (k : Fin s.children) :
    (s.read one two k).map f = s.read (fun q => (one q).map f) (fun q => (two q).map f) k := by
  unfold PortShape.read
  rw [List.map_filterMap]
  congr 1
  funext r
  cases r <;> rfl

variable {Op : Nat → Type}

structure PortLayout (D : CircuitDescription Op) extends PortShape where
  /-- the child that computes or supplies the gate -/
  owner : D.Gate → Option (SPOT.Partition.Child fun _ : Fin blocks => children)
  one : Fin blocks → List (Port D.Gate)
  two : Fin blocks → List (Port D.Gate)
  /-- the slot of the port that lists the gate -/
  slot : D.Gate → Option Nat

namespace PortLayout
variable {D : CircuitDescription Op} (L : PortLayout D) {width : Nat}

/-- The blocks and their children as one partition of the gates. -/
abbrev partition : SPOT.Partition D.Gate (Fin L.blocks) := ⟨fun _ => L.children, L.owner⟩

def child (j : Fin L.blocks) (k : Fin L.children) : D.Gate → Prop := L.partition.child j k

/-- A stage-one block is its children together. -/
def parent (j : Fin L.blocks) : D.Gate → Prop := L.partition.parent j

/-- The ports of a child, without commitments. -/
def listed (j : Fin L.blocks) (k : Fin L.children) : List (Port D.Gate) :=
  L.read (fun q => (L.one j)[q]?) (fun q => (L.two j)[q]?) k

/-- The stage-one entries of every block. Commitment q of block j is `c j q`. -/
def first (c : Fin L.blocks → Nat → Bits width) : Ports D.Gate width :=
  (List.finRange L.blocks).flatMap fun j => (L.one j).zipIdx.map fun (p,q) => (p,c j q)

/-- The stage-two entries of one block. -/
def second (c : Nat → Bits width) (j : Fin L.blocks) : Ports D.Gate width :=
  (L.two j).zipIdx.map fun (p,q) => (p,c q)

/-- The ports of a child's statement with their commitments. -/
def ports (one : Fin L.blocks → Nat → Bits width) (two : Nat → Bits width)
    (j : Fin L.blocks) (k : Fin L.children) : Ports D.Gate width :=
  L.read (fun q => (L.one j)[q]?.map (·,one j q)) (fun q => (L.two j)[q]?.map (·,two q)) k

/-- The statement of child k of block j: its gates, and its ports with
    the commitments the two stages assign them. -/
def statement {Blind : Type} (commit : Commitment Blind width) (one : Fin L.blocks → Nat → Bits width)
    (two : Nat → Bits width) (j : Fin L.blocks) (k : Fin L.children) : CircuitStatement D commit :=
  ⟨L.child j k,L.ports one two j k⟩

/-- Every block has the shape's number of ports in each stage. -/
def sized : Bool := (List.finRange L.blocks).all fun j => (L.one j).length == L.ones && (L.two j).length == L.twos

/-- The commitments of a child's statement, in order, are the ones the
    shape selects from the two messages. The circuit plays no part. -/
theorem commitments (ok : L.sized = true) {α : Type} (f : α → Bits width) (one two : Nat → α)
    (j : Fin L.blocks) (k : Fin L.children) :
    (L.ports (fun j q => f (one (L.ones*j.val+q))) (fun q => f (two q)) j k).map (·.2) =
      (L.select one two j k).map f := by
  have size := Bool.and_eq_true_iff.mp (List.all_eq_true.mp ok j (List.mem_finRange j))
  unfold ports PortShape.select
  rw [PortShape.read_map, PortShape.read_map]
  congr 1 <;> funext q
  · rw [Option.map_map, ← beq_iff_eq.mp size.1]
    by_cases lt : q < (L.one j).length
    · rw [List.getElem?_eq_getElem lt, ite_eq_left lt]; rfl
    · rw [List.getElem?_eq_none (Nat.le_of_not_lt lt), ite_eq_right lt]; rfl
  · rw [Option.map_map, ← beq_iff_eq.mp size.2]
    by_cases lt : q < (L.two j).length
    · rw [List.getElem?_eq_getElem lt, ite_eq_left lt]; rfl
    · rw [List.getElem?_eq_none (Nat.le_of_not_lt lt), ite_eq_right lt]; rfl

/-! ## The checks -/

def covers (c : Option (SPOT.Partition.Child fun _ : Fin L.blocks => L.children)) (g : D.Gate) : Bool :=
  match c with
  | none => true
  | some ⟨j,k⟩ => (L.listed j k).any (·.gates.contains g)

/-- Every gate on a child's boundary is in one of its ports: its primary
    inputs, what it reads from another child, what another child reads
    from it, and the circuit's outputs. -/
def ported : Bool :=
  ((List.finRange D.size).all fun h =>
    (D.computed h || L.covers (L.owner h) h) &&
    (D.sources h).all fun g => L.owner g == L.owner h || (L.covers (L.owner h) g && L.covers (L.owner g) g)) &&
  (List.finRange D.outputCount).all fun i => L.covers (L.owner (D.output i)) (D.output i)

/-- No gate reads an owned gate of another block. -/
def closed : Bool :=
  (List.finRange D.size).all fun h => (D.sources h).all fun g =>
    (L.owner g).isNone || (L.owner g).map (·.1) == (L.owner h).map (·.1)

def stageOne : List (Port D.Gate) := (List.finRange L.blocks).flatMap L.one

/-- Every gate knows the slot of its port, and no two ports that one
    first sample brings together have the same slot. -/
def separate : Bool :=
  let placed := fun (p : Port D.Gate) => p.gates.all fun g => L.slot g == some p.slot
  L.stageOne.all placed && (List.finRange L.blocks).all fun i =>
    (L.two i).all placed && decide ((L.stageOne ++ L.two i).map (·.slot)).Nodup

/-- A stage-two port lies inside its block: its gates are computed by the
    block and are not outputs of the circuit. -/
def interior : Bool :=
  (List.finRange L.blocks).all fun j => (L.two j).all fun p => p.gates.all fun g =>
    (L.owner g).map (·.1) == some j && D.computed g && (List.finRange D.outputCount).all (D.output · != g)

def check : Bool := L.ported && L.closed && L.separate && L.interior

end PortLayout
end Verity.Security.Sampled
