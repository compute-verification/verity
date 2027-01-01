module

public import verity.circuits.Subcircuit

@[expose] public section

namespace Verity
def SelectionTree.find {G : Type} : SelectionTree G → List Nat → Option (List G × List G)
  | .leaf ops outs, [] => some (ops,outs)
  | .group (n := n) child, i::rest =>
    if h : i < n then (child ⟨i,h⟩).find rest else none
  | _, _ => none

/-- The computation gates of a selection, in circuit order. -/
def GateSelection.gates {n : Nat} (q : GateSelection (Fin n)) :=
  (List.finRange n).filter q.contains

variable {Op : Nat → Type}
namespace CircuitDescription
variable (d : CircuitDescription Op)
def locate := d.parts.find

/-- Read only the selected gates. External uses occur in operation and port
    order, with repetitions. The construction interprets them as operands. -/
def query (path : List Nat) : Option (GateSelection d.Gate) :=
  match d.locate path with
  | none => none
  | some (ops,outs) =>
    if ops.Nodup ∧ ops.all d.computed = true ∧ outs.all ops.contains = true then
      some ⟨ops.contains, (ops.flatMap d.sources).filter (!ops.contains ·), outs⟩
    else none

theorem query_sound {path : List Nat} {device : GateSelection d.Gate}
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

/-- An ordered query can repeat an input. Its support is exactly the
    input set of the minimal subcircuit on the selected computation gates.
    The requested outputs can be a strict subset of the boundary. -/
theorem query_inputs {path : List Nat} {q : GateSelection d.Gate}
    (found : d.query path = some q) (g : d.Gate) :
    g ∈ q.inputs ↔ d.enters (fun i => q.contains i = true) g := by
  obtain ⟨ops,_,_,valid,_,contains,inputs⟩ := d.query_sound found
  simp [inputs,contains,enters,List.mem_flatMap]
  grind

theorem query_one {path : List Nat} {g : d.Gate} {a : Nat} {op : Op a}
    {src : Fin a → Fin g.val}
    (located : d.locate path = some ([g],[g])) (gate : d.gate g = .apply op src) :
    d.query path = some ⟨(· == g),List.ofFn (fun i => (src i).castLE (Nat.le_of_lt g.isLt)),[g]⟩ := by
  simp [query, located, computed, gate, sources]
  constructor
  · funext i
    apply Bool.eq_iff_iff.mpr; simp
  · exact fun j eq => (Nat.ne_of_lt (src j).isLt) (congrArg Fin.val eq)

/-- Restrict a partition to the computation gates in the part of g.
    Enumerate each boundary gate once in circuit order. -/
def part (π : Setoid d.Gate) [DecidableRel π.r] (g : d.Gate) : GateSelection d.Gate :=
  let inside := fun h => d.computed h && decide (π.r g h)
  let gates := List.finRange d.size
  let reads := (gates.filter inside).flatMap d.sources
  let uses := (gates.filter (!inside ·)).flatMap d.sources
  ⟨inside, gates.filter fun h => !inside h && reads.contains h,
    gates.filter fun h => inside h && ((List.ofFn d.output).contains h || uses.contains h)⟩

/-- Including a primary input in the same part never makes it a computation
    gate. A result is exposed even if no other gate uses it. -/
theorem part_correct (π : Setoid d.Gate) [DecidableRel π.r] (g h : d.Gate) :
    let H := fun i => d.computed i = true ∧ π.r g i
    let S := d.minimal H (fun _ a => a.1)
    let q := d.part π g
    (q.contains h = true ↔ S.computes h) ∧
    (h ∈ q.inputs ↔ S.inputs h) ∧ (h ∈ q.outputs ↔ S.outputs h) := by
  simp [part,minimal,enters,exits,List.mem_flatMap,List.mem_ofFn]
  grind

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
