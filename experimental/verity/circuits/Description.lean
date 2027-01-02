/- The same gate language describes the actual unrolling C and declarations D.
   For physical statements, Accounting.Blocks places gates of C in space and time.
   A path into D or a block of D supplies no such placement by itself. -/
module

public import verity.Family

@[expose] public section

namespace Verity

/-- Each input or operation produces one value. A wire names an earlier gate. -/
inductive Gate (Op : Nat → Type) (index : Nat) where
  | input
  | apply {arity : Nat} (op : Op arity) (source : Fin arity → Fin index)

@[simp] def Gate.isOperation {Op : Nat → Type} {i : Nat} : Gate Op i → Bool
  | .input => false
  | .apply .. => true

structure GateSelection (G : Type) where
  contains : G → Bool
  inputs : List G
  outputs : List G

/-- Paths walk a finite tree. A leaf selects operations and their outputs.
    The circuit supplies all input wires, including repeated uses. -/
inductive SelectionTree (G : Type) where
  | empty
  | leaf (ops outputs : List G)
  | group {n : Nat} (child : Fin n → SelectionTree G)

/-- One reached annotation. The path counts siblings from zero, including
    scan and iteration scopes. Positions delimit a half-open interval in
    the gate table. The static index uses symbolic wires. A realized
    circuit numbers its tags and wires. Both retain order and aliases. -/
structure Call (Tag : Type := Nat) (Wire : Type := Nat) where
  tag : Tag
  path : List Nat
  start : Nat
  stop : Nat
  inputs : Family Wire
  outputs : Family Wire
  deriving Repr, DecidableEq

/-- Embed a call in a larger computation. A forwarded input may refer
    to a wire before the interval, so positions and sources map separately. -/
def Call.reindex {T W V : Type} (c : Call T W) (pos : Nat → Nat)
    (wire : W → V) (slot : Option Nat := none) : Call T V :=
  let path := match slot with | none => c.path | some i => i :: c.path
  ⟨c.tag, path, pos c.start, pos c.stop, c.inputs.map wire, c.outputs.map wire⟩

structure CircuitDescription (Op : Nat → Type) where
  size : Nat
  gate : (i : Fin size) → Gate Op i.val
  outputCount : Nat
  output : Fin outputCount → Fin size
  parts : SelectionTree (Fin size) := .empty
  /-- One wire per reached branch, in order and with repetitions. -/
  tests : List (Fin size) := []
  calls : List Call := []

/-- Branches accept exactly the two Boolean values. A predicate on a
    word must first produce a Boolean on a wire of its own. -/
class BooleanValue (V : Type) where
  flag : Bool → V
  read? : V → Option Bool
  read_iff : ∀ v b, read? v = some b ↔ v = flag b

instance : BooleanValue Bool where
  flag := id
  read? := some
  read_iff _ _ := by simp

instance {α : Type} : BooleanValue (Bool ⊕ α) where
  flag := Sum.inl
  read? := Sum.elim some (fun _ => none)
  read_iff v b := by cases v <;> simp

variable {Op : Nat → Type}
namespace CircuitDescription
variable (d : CircuitDescription Op)
abbrev Gate := Fin d.size
/-- Execution assigns a value to each wire. Advice only assigns tested flags. -/
abbrev Trace (V : Type := Bool) := d.Gate → V
abbrev PartialTrace := d.Gate → Option Bool

def decisions {V : Type} (τ : d.Trace V) := d.tests.map τ

/-- Restrict a trace to the wires tested on this path. -/
def tested {V : Type} [BooleanValue V] (τ : d.Trace V) : d.PartialTrace :=
  fun i => if i ∈ d.tests then BooleanValue.read? (τ i) else none

def computed (g : d.Gate) : Bool :=
  (d.gate g).isOperation

/-- Gates that perform operations, in circuit order. Input gates are free. -/
def computedGates : List d.Gate := (List.finRange d.size).filter d.computed

abbrev InputGate := {g : d.Gate // d.computed g = false}

/-- Each computation gate (including a constant) and each reached test costs one. -/
def unitWork : Nat := d.computedGates.length + d.tests.length

def sources (g : d.Gate) : List d.Gate :=
  match d.gate g with
  | .input => []
  | .apply _ src => List.ofFn fun i => (src i).castLE (Nat.le_of_lt g.isLt)

/-- Primary inputs inside the block and external sources read by it. -/
def enters (inside : d.Gate → Prop) (g : d.Gate) : Prop :=
  (inside g ∧ d.computed g = false) ∨
  (¬inside g ∧ ∃ h, inside h ∧ g ∈ d.sources h)

/-- Circuit outputs in the block and values used outside it. -/
def exits (inside : d.Gate → Prop) (g : d.Gate) : Prop :=
  inside g ∧ ((∃ i, d.output i = g) ∨ ∃ h, ¬inside h ∧ g ∈ d.sources h)

/-- A wire crossing a block boundary names the same gate on both sides. -/
def boundary (inside : d.Gate → Prop) (g : d.Gate) : Prop :=
  d.enters inside g ∨ d.exits inside g

def agrees {V : Type} [BooleanValue V] (fixed : d.PartialTrace) (τ : d.Trace V) : Prop :=
  ∀ g b, fixed g = some b → τ g = BooleanValue.flag b

def correctAt {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V)
    (τ : d.Gate → V) (g : d.Gate) : Prop :=
  match d.gate g with
  | .input => True
  | .apply op source => τ g = eval op (fun i => τ ((source i).castLE (Nat.le_of_lt g.isLt)))

/-- Structural growth. A later claim reusing earlier values also needs
    agreement on the old sources it reads. Query paths can change. -/
def grows (next : CircuitDescription Op) : Prop :=
  ∃ h : d.size ≤ next.size, (∀ i : d.Gate, d.gate i = next.gate (i.castLE h)) ∧
    d.tests.map (Fin.castLE h) <+: next.tests ∧
    ∃ e : d.outputCount ≤ next.outputCount, ∀ j, (d.output j).castLE h = next.output (j.castLE e)

section
variable {V : Type} (C : CircuitDescription Op) (eval : ∀ {n}, Op n → (Fin n → V) → V)

/-- The assignment supplies only input gates. Computed gates follow their wires. -/
def evaluate (x : C.Gate → V) (g : C.Gate) : V :=
  match C.gate g with
  | .input => x g
  | .apply op src => eval op fun i =>
      evaluate x ((src i).castLE (Nat.le_of_lt g.isLt))
termination_by g.val
decreasing_by exact (src i).isLt

end
end CircuitDescription

/-- Validity relates a circuit and its trace to the chosen gate semantics. -/
structure Computation (Op : Nat → Type) (V : Type := Bool) where
  circuit : CircuitDescription Op
  trace : circuit.Trace V

namespace Computation
variable {Op : Nat → Type} {V : Type} (C : Computation Op V)

def inputs : List V :=
  (List.finRange C.circuit.size).filterMap fun i =>
    if C.circuit.computed i then none else some (C.trace i)

def decisions := C.circuit.decisions C.trace

/-- Read the branch decisions from a candidate trace in order.
    Invalid candidates may have a data value in a flag position. -/
def decisionBits? [BooleanValue V] : Option (List Bool) :=
  C.decisions.mapM BooleanValue.read?

def Valid (eval : ∀ {k}, Op k → (Fin k → V) → V) : Prop :=
  ∀ i, C.circuit.correctAt eval C.trace i

end Computation
end Verity
