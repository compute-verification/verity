module

public import verity.circuits.Query
public import verity.circuits.Partition

@[expose] public section

namespace Verity.Repeat

variable {Op : Nat → Type} {a u count : Nat} (op : Fin count → Op a)

def result (u : Nat) (j : Fin count) : Fin (u + count) := ⟨u + j.val, by omega⟩

/-- Operation j consumes earlier wires and produces gate u+j. Its path
    is [j], independent of which outputs the enclosing circuit returns. -/
def ofOperations {m : Nat} {arity : Fin count → Nat}
    (op : (j : Fin count) → Op (arity j))
    (ports : (j : Fin count) → Fin (arity j) → Fin (u + j.val))
    (outputs : Fin m → Fin (u + count)) : CircuitDescription Op where
  size := u + count
  gate g :=
    if h : g.val < u then .input
    else
      let j : Fin count := ⟨g.val - u, by omega⟩
      .apply (op j) fun i => (ports j i).castLE (by dsimp [j]; omega)
  outputCount := m
  output := outputs
  parts := .group fun j : Fin count => .leaf [result u j] [result u j]

/-- A scan returns every result, in order. -/
def scan (ports : (j : Fin count) → Fin a → Fin (u + j.val)) : CircuitDescription Op :=
  ofOperations (arity := fun _ => a) op ports (result u)

/-- Independent iterations can only read external inputs. -/
def map (inputs : Fin count → Fin a → Fin u) : CircuitDescription Op :=
  scan (u := u) op fun j i => (inputs j i).castLE (by omega)

/-- The query and the gate agree on every port, including repeated sources. -/
theorem addresses {m : Nat} {arity : Fin count → Nat}
    (op : (j : Fin count) → Op (arity j))
    (ports : (j : Fin count) → Fin (arity j) → Fin (u + j.val))
    (outputs : Fin m → Fin (u + count)) (j : Fin count) :
    (ofOperations op ports outputs).query [j.val] = some
      ⟨(· == result u j), List.ofFn (fun i => (ports j i).castLE (by change _ ≤ u + count; omega)),
        [result u j]⟩ ∧
    (ofOperations op ports outputs).gate (result u j) = .apply (op j) (ports j) := by
  have gate : (ofOperations op ports outputs).gate (result u j) = .apply (op j) (ports j) := by
    have idx : ∀ h, (⟨u + j.val - u,h⟩ : Fin count) = j := by intro; ext; simp
    have same (k : Fin count) (le : u + k.val ≤ u + j.val) (eq : k = j) :
        Gate.apply (op k) (fun i => (ports k i).castLE le) = Gate.apply (op j) (ports j) := by
      subst k
      rfl
    simp only [ofOperations, result, Nat.not_lt.mpr (Nat.le_add_right u j.val), ↓reduceDIte]
    exact same _ _ (idx _)
  exact ⟨CircuitDescription.query_one _
    (by simp [CircuitDescription.locate, SelectionTree.find, ofOperations, j.isLt]) gate, gate⟩

/-- Group results by iteration. External inputs lie outside the partition. -/
def grouped (u groups width : Nat) : SPOT.Partition (Fin (u + groups * width)) (Fin groups) where
  children _ := width
  assign g := if h : g.val < u then none else
    (SPOT.Partition.uniform groups width).assign ⟨g.val-u, by omega⟩

theorem grouped_child {groups width : Nat} (b : Fin groups) (k : Fin width)
    (g : Fin (u + groups * width)) :
    (grouped u groups width).child b k g ↔ g = result u (SPOT.Partition.index b k) := by
  constructor
  · intro h
    change (if h : g.val < u then none else
      (SPOT.Partition.uniform groups width).assign ⟨g.val-u, by omega⟩) = some ⟨b,k⟩ at h
    split at h
    · contradiction
    next outside =>
      have eq := congrArg (fun i : SPOT.Partition.Child (fun _ : Fin groups => width) =>
        i.fst.val * width + i.snd.val) (Option.some.inj h)
      change (g.val-u) / width * width + (g.val-u) % width = b.val * width + k.val at eq
      rw [Nat.mul_comm, Nat.div_add_mod] at eq
      apply Fin.ext
      change g.val = u + (b.val * width + k.val)
      omega
  · rintro rfl
    let j := SPOT.Partition.index b k
    change (grouped u groups width).child b k (result u j)
    have eq : ∀ h, (⟨u + j.val - u,h⟩ : Fin (groups * width)) = j := by intro; ext; simp
    simp only [SPOT.Partition.child,grouped,result,Nat.not_lt.mpr (Nat.le_add_right u j.val),↓reduceDIte,eq]
    exact SPOT.Partition.assign_index b k

end Verity.Repeat
