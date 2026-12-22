import verity.Dataflow
import verity.circuits.Description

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
    to bounded indices. No grouping or resource claims are implicit. -/
def circuit (p : Dataflow Op (Fin n) (Fin m)) (mux : Option (Op 3) := none) : Option (CircuitDescription Op) := do
  let (outs, gates) ← (p.foldM (emit n) (fun _ => select n mux) Fin.val).run #[]
  let size := n + gates.size
  let read := fun i : Fin size =>
    if h : i.val < n then some (Gate.input (Op := Op) (index := i.val))
    else
      let ⟨_, op, args⟩ : Σ k, Op k × (Fin k → Nat) := gates[i.val - n]'(by unfold size at i; omega)
      if f : ∀ j, args j < i.val then
        some (Gate.apply op (fun j => ⟨args j, f j⟩))
      else none
  if ok : (∀ i, (read i).isSome = true) ∧ (∀ j, outs j < size) then
    return ⟨size, fun i => (read i).get (ok.1 i), m, fun j => ⟨outs j, ok.2 j⟩, .empty⟩
  else none

end Verity.Dataflow
