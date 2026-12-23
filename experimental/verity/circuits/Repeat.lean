import verity.circuits.Query
import verity.circuits.Partition

namespace Verity.Repeat

variable {Op : Nat → Type} {a u count : Nat} (op : Fin count → Op a)

def result (u : Nat) (j : Fin count) : Fin (u + count) := ⟨u + j.val, by omega⟩

variable (ports : (j : Fin count) → Fin a → Fin (u + j.val))

/-- One operation per iteration. The first u gates are external inputs.
    A port may read any of these or a result from a previous iteration. -/
def scan : CircuitDescription Op where
  size := u + count
  gate g :=
    if h : g.val < u then .input
    else
      let j : Fin count := ⟨g.val - u, by omega⟩
      .apply (op j) fun i => (ports j i).castLE (by dsimp [j]; omega)
  outputCount := count
  output := result u
  parts := .group fun j : Fin count => .leaf [result u j] [result u j]

/-- Independent iterations can only read external inputs. -/
def map (inputs : Fin count → Fin a → Fin u) : CircuitDescription Op :=
  scan (u := u) op fun j i => (inputs j i).castLE (by omega)

/-- The query and the gate agree on every port, including repeated sources. -/
theorem addresses (j : Fin count) :
    (scan op ports).query [j.val] = some
      ⟨(· == result u j), List.ofFn (fun i => (ports j i).castLE (by change _ ≤ u + count; omega)),
        [result u j]⟩ ∧
    (scan op ports).gate (result u j) = .apply (op j) (ports j) := by
  have gate : (scan op ports).gate (result u j) = .apply (op j) (ports j) := by
    have idx : ∀ h, (⟨u + j.val - u,h⟩ : Fin count) = j := by intro; ext; simp
    simp [scan, result, Fin.castLE, Nat.not_lt.mpr (Nat.le_add_right u j.val)]
    funext i
    exact Fin.ext (congrArg (fun k => (ports k i).val) (idx _))
  exact ⟨CircuitDescription.query_one _ (by simp [CircuitDescription.locate, Subcircuits.find, scan, j.isLt]) gate, gate⟩

/-- Group results by iteration. External inputs lie outside the partition. -/
def grouped (u groups width : Nat) : Partition (Fin (u + groups * width)) (Fin groups) where
  children _ := width
  assign g := if h : g.val < u then none else
    (Partition.uniform groups width).assign ⟨g.val-u, by omega⟩

/-- The same index selects a child of the partition and a leaf of the
    circuit. Querying the leaf reads just this operation and its ports. -/
theorem grouped_query {groups width : Nat} (ops : Fin (groups * width) → Op a)
    (src : (j : Fin (groups * width)) → Fin a → Fin (u + j.val))
    (b : Fin groups) (k : Fin width) :
    let j := Partition.index b k
    (grouped u groups width).child b k (result u j) ∧
    (scan ops src).query [j.val] = some
      ⟨(· == result u j), List.ofFn (fun i => (src j i).castLE (by change _ ≤ u + groups * width; omega)),
        [result u j]⟩ := by
  intro j
  refine ⟨?_, (addresses ops src j).1⟩
  have eq : ∀ h, (⟨u + j.val - u,h⟩ : Fin (groups * width)) = j := by intro; ext; simp
  simp only [Partition.child,grouped,result,Nat.not_lt.mpr (Nat.le_add_right u j.val),↓reduceDIte,eq]
  exact Partition.assign_index b k

end Verity.Repeat
