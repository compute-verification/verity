import verity.Dataflow
import verity.circuits.Repeat

set_option autoImplicit false
namespace Verity.Dataflow
variable {Op : Nat → Type} {n m : Nat}

/-- Emit in dependency order. The first n positions are primary inputs. -/
private abbrev Gates (Op : Nat → Type) := Array (Σ k, Op k × (Fin k → Nat))

private def emit (n : Nat) {k : Nat} (op : Op k) (args : Fin k → Nat) :
    StateT (Gates Op) Option Nat := fun gates =>
  some (n + gates.size, gates.push ⟨k, op, args⟩)

/-- A fixed circuit evaluates both arms. The supplied ternary gate must
    select its second or third input according to its first input. -/
private def select (n : Nat) (mux : Option (Op 3)) {k : Nat} (b : Nat)
    (yes no : Unit → StateT (Gates Op) Option (Fin k → Nat)) :
    StateT (Gates Op) Option (Fin k → Nat) := do
  let t ← yes ()
  let f ← no ()
  let start := n + (← get).size
  for i in List.finRange k do
    let some gate := mux | failure
    let _ ← emit n gate (fun j => match j.val with | 0 => b | 1 => t i | _ => f i)
  return fun i => start + i.val

/-- Reify a fixed graph. Check the final wire numbering when converting
    to bounded indices. Every emitted operation has a path, including both arms of a choice. -/
def circuit (p : Dataflow Op GatesOnly (Fin n) (Fin m)) (mux : Option (Op 3) := none) : Option (CircuitDescription Op) := do
  let (outs, gates) ← (p.foldM (emit n) (fun h => h.elim) (fun _ => select n mux) Fin.val).run #[]
  let row := fun i : Fin gates.size => gates[i]
  if ok : (∀ (i : Fin gates.size) (j : Fin (row i).1), (row i).2.2 j < n + i.val) ∧
      (∀ j, outs j < n + gates.size) then
    return Repeat.ofOperations (u := n) (arity := fun i => (row i).1)
      (fun i => (row i).2.1) (fun i j => ⟨(row i).2.2 j, ok.1 i j⟩) (fun j => ⟨outs j, ok.2 j⟩)
  else none

end Verity.Dataflow
