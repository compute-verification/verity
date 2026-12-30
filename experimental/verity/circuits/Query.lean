module

public import verity.circuits.Description

@[expose] public section

namespace Verity
def Subcircuits.find {G : Type} : Subcircuits G → List Nat → Option (List G × List G)
  | .leaf ops outs, [] => some (ops,outs)
  | .group (n := n) child, i::rest =>
    if h : i < n then (child ⟨i,h⟩).find rest else none
  | _, _ => none

variable {Op : Nat → Type}
namespace CircuitDescription
variable (d : CircuitDescription Op)
def locate := d.parts.find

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
