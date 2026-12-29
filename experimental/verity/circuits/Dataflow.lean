module

public import verity.circuits.Program
public import verity.circuits.Repeat

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Verity.Dataflow
open Program (BitOp)
variable {n m : Nat}

/-- The first n wires are inputs. Append pairs of NAND operands in dependency order. -/
private abbrev Gates := Array (Nat × Nat)

private def nand (n a b : Nat) : StateM Gates Nat :=
  fun gates => (n + gates.size, gates.push (a,b))

private def emit (n : Nat) : ∀ {k}, BitOp k → (Fin k → Nat) → StateM Gates Nat
  | _, .nand, xs => nand n (xs 0) (xs 1)

/-- A fixed circuit includes both arms. Invert the selector once and
    spend three more NANDs per selected wire. -/
private def select (n : Nat) {k : Nat} (b : Nat)
    (yes no : Unit → StateM Gates (Fin k → Nat)) : StateM Gates (Fin k → Nat) := do
  let t ← yes ()
  let f ← no ()
  if k = 0 then return t
  let neg ← nand n b b
  let start := n + (← get).size
  for i in List.finRange k do
    let x ← nand n b (t i)
    let y ← nand n neg (f i)
    let _ ← nand n x y
  return fun i => start + 3 * i.val + 2

/-- Lower a bit graph with no interactive ports to a fixed NAND circuit. -/
def circuit (p : Dataflow (Instruction BitOp GatesOnly) (Fin n) (Fin m)) : Option (CircuitDescription BitOp) := do
  let (outs, gates) := (p.foldActions (emit n) (fun h => h.elim) (fun _ => select n) Fin.val).run #[]
  let src (i : Fin gates.size) (j : Fin 2) := if j == 0 then gates[i].1 else gates[i].2
  if ok : (∀ (i : Fin gates.size) j, src i j < n + i.val) ∧
      (∀ j, outs j < n + gates.size) then
    return Repeat.ofOperations (u := n) (count := gates.size) (arity := fun _ => 2)
      (fun _ => .nand) (fun i j => ⟨src i j, ok.1 i j⟩) (fun j => ⟨outs j, ok.2 j⟩)
  else none

end Verity.Dataflow
