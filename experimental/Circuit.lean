/- The same gate language describes the actual unrolling C and declarations D.
   For physical statements, Accounting.Blocks places gates of C in space and time.
   A path into D or a block of D supplies no such placement by itself. -/
namespace Verity

/-- Each input or operation produces one value. A wire names an earlier gate. -/
inductive Gate (Op : Nat → Type) (index : Nat) where
  | input
  | apply {arity : Nat} (op : Op arity) (source : Fin arity → Fin index)

structure SubcircuitDescription (G : Type) where
  contains : G → Bool
  inputs : List G
  outputs : List G

/-- Paths walk a finite tree. A leaf selects operations and their outputs.
    The circuit supplies all input wires, including repeated uses. -/
inductive Subcircuits (G : Type) where
  | empty
  | leaf (ops outputs : List G)
  | group {n : Nat} (child : Fin n → Subcircuits G)

def Subcircuits.find {G : Type} : Subcircuits G → List Nat → Option (List G × List G)
  | .leaf ops outs, [] => some (ops,outs)
  | .group (n := n) child, i::rest =>
    if h : i < n then (child ⟨i,h⟩).find rest else none
  | _, _ => none

structure CircuitDescription (Op : Nat → Type) where
  size : Nat
  gate : (i : Fin size) → Gate Op i.val
  outputCount : Nat
  output : Fin outputCount → Fin size
  parts : Subcircuits (Fin size) := .empty

variable {Op : Nat → Type}
namespace CircuitDescription
variable (d : CircuitDescription Op)
abbrev Gate := Fin d.size
/-- Verity uses one bit per gate. -/
abbrev Trace := d.Gate → Bool
abbrev PartialTrace := d.Gate → Option Bool

def locate := d.parts.find

def computed (g : d.Gate) : Bool :=
  match d.gate g with | .input => false | .apply .. => true

def sources (g : d.Gate) : List d.Gate :=
  match d.gate g with
  | .input => []
  | .apply _ src => List.ofFn fun i => (src i).castLE (Nat.le_of_lt g.isLt)

/-- Read only the selected gates. External uses occur in operation and port
    order, with repetitions. The construction interprets them as operands. -/
def query (path : List Nat) : Option (SubcircuitDescription d.Gate) :=
  match d.locate path with
  | none => none
  | some (ops,outs) =>
    if ops.Nodup ∧ ops.all d.computed = true ∧ outs.all ops.contains = true then
      some ⟨ops.contains, (ops.flatMap d.sources).filter (!ops.contains ·), outs⟩
    else none

theorem query_sound {path : List Nat} {device : SubcircuitDescription d.Gate}
    (found : d.query path = some device) :
    ∃ ops, d.locate path = some (ops,device.outputs) ∧ ops.Nodup ∧
      (∀ g ∈ ops, d.computed g = true) ∧ (∀ g ∈ device.outputs, g ∈ ops) ∧
      device.contains = ops.contains ∧
      device.inputs = (ops.flatMap d.sources).filter (!ops.contains ·) := by
  unfold query at found
  split at found
  · contradiction
  · split at found
    · rename_i ok
      cases Option.some.inj found
      refine ⟨_, by assumption, ok.1, List.all_eq_true.mp ok.2.1, ?_, rfl, rfl⟩
      simpa using ok.2.2
    · contradiction

theorem query_one {path : List Nat} {g : d.Gate} {a : Nat} {op : Op a}
    {src : Fin a → Fin g.val}
    (located : d.locate path = some ([g],[g])) (gate : d.gate g = .apply op src) :
    d.query path = some ⟨(· == g),List.ofFn (fun i => (src i).castLE (Nat.le_of_lt g.isLt)),[g]⟩ := by
  simp [query, located, computed, gate, sources]
  constructor
  · funext i
    apply Bool.eq_iff_iff.mpr; simp
  · exact fun j eq => (Nat.ne_of_lt (src j).isLt) (congrArg Fin.val eq)

def agrees (fixed : d.PartialTrace) (τ : d.Trace) : Prop :=
  ∀ g v, fixed g = some v → τ g = v

def correctAt {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V)
    (τ : d.Gate → V) (g : d.Gate) : Prop :=
  match d.gate g with
  | .input => True
  | .apply op source => τ g = eval op (fun i => τ ((source i).castLE (Nat.le_of_lt g.isLt)))

/-- Structural growth. A later claim reusing earlier values also needs
    agreement on the old sources it reads. Query paths can change. -/
def grows (next : CircuitDescription Op) : Prop :=
  ∃ h : d.size ≤ next.size, (∀ i : d.Gate, d.gate i = next.gate (i.castLE h)) ∧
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

theorem evaluate_correct (x : C.Gate → V) (g : C.Gate) :
    C.correctAt eval (evaluate C eval x) g := by
  unfold CircuitDescription.correctAt
  cases h : C.gate g with
  | input => trivial
  | apply op src => rw [evaluate, h]

theorem evaluate_input (x : C.Gate → V) (g : C.Gate) (h : C.computed g = false) :
    evaluate C eval x g = x g := by
  rw [evaluate]
  cases gate : C.gate g with
  | input => rfl
  | apply op src => simp [CircuitDescription.computed, gate] at h

theorem evaluate_eq (x y : C.Gate → V) (valid : ∀ g, C.correctAt eval y g)
    (h : ∀ g, C.computed g = false → x g = y g) : evaluate C eval x = y := by
  funext g
  induction g using (measure (fun i : C.Gate => i.val)).wf.induction with
  | h g ih =>
    rw [evaluate]
    have eq := valid g
    unfold CircuitDescription.correctAt at eq
    cases gate : C.gate g with
    | input => exact h g (by simp [CircuitDescription.computed, gate])
    | apply op src =>
      rw [gate] at eq
      rw [eq]
      apply congrArg (eval op)
      funext i
      exact ih _ (src i).isLt

theorem evaluate_congr (x y : C.Gate → V) (h : ∀ g, C.computed g = false → x g = y g) :
    evaluate C eval x = evaluate C eval y :=
  evaluate_eq C eval x _ (evaluate_correct C eval y) fun g hg =>
    (h g hg).trans (evaluate_input C eval y g hg).symm

end
end CircuitDescription
end Verity

namespace Verity

/-- Resolve a flat operand to whole producer rows. The first wire nominates a
    row. Every wire must match that row in order, including repeated uses. -/
def resolveRows {G R : Type} [BEq G] (width : Nat) (source : G → Option R)
    (wire : R → Nat → G) (inputs : Array G) : Option (Array R) := do
  guard (width > 0 && inputs.size % width == 0)
  let mut rows := #[]
  for i in [:inputs.size / width] do
    let r ← source (← inputs[i*width]?)
    for j in [:width] do
      guard ((← inputs[i*width+j]?) == wire r j)
    rows := rows.push r
  return rows

end Verity
