import Circuit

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
  locate
    | [k] => if h : k < count then
        let g := result u ⟨k,h⟩
        some ([g],[g])
      else none
    | _ => none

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
  exact ⟨CircuitDescription.query_one _ (by simp [scan, j.isLt]) gate, gate⟩

end Verity.Repeat
