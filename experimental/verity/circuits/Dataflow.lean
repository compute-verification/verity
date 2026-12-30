module

public import verity.Program
public import verity.circuits.Program
public import verity.circuits.Repeat

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Dataflow.Program
open Verity.Program (BitOp)
universe v
variable {Tag : Type v} {I O : Type} {n m : Nat}
local notation "P" => Program (Instruction BitOp GatesOnly) Tag

/-- One output is (b ∧ t) ∨ (¬b ∧ f). Each pair supplies its two NAND inputs. -/
private def muxBit : P (Empty ⊕ (Fin 2 ⊕ Fin 2)) (Empty ⊕ Unit) :=
  .let (.prim (.action .nand)) (Sum.inr ∘ Sum.inl) <|
  .let (.prim (.action .nand)) (Sum.inl ∘ Sum.inr ∘ Sum.inr) <|
  .let (.prim (.action .nand)) (fun i => if i == 0 then .inl (.inr ()) else .inr ()) <|
  .ret (Sum.elim Empty.elim Sum.inr)

/-- Invert the selector once and spend three NANDs per output in wire order. -/
private def mux (b : I) (o : Numbering O) : P ((I ⊕ O) ⊕ O) O :=
  if o.size == 0 then .ret (Sum.inl ∘ Sum.inr)
  else
    .let (.prim (.action .nand)) (fun _ => .inl (.inl b)) <|
    .let (.scan o.size muxBit) (Sum.elim Empty.elim fun (i,side) =>
      match side with
      | .inl j => if j == 0 then .inl (.inl (.inl b)) else .inl (.inl (.inr (o.name i)))
      | .inr j => if j == 0 then .inr () else .inl (.inr (o.name i))) <|
    .ret (fun i => .inr (.inr (o.index i, ())))

/-- Replace every conditional by both arms followed by a selector. -/
private def fixed : {I O : Type} → (p : P I O) → Orders p → P I O
  | _, _, .prim g, _ => .prim g
  | _, _, .ret out, _ => .ret out
  | _, _, .let p args rest, a => .let (fixed p a.1) args (fixed rest a.2)
  | _, _, .branch b yes no, a =>
    .let (fixed yes a.2.1) id <| .let (fixed no a.2.2) Sum.inl <| mux b a.1
  | _, _, .scan k step, a => .scan k (fixed step a)
  | _, _, .annotate tag p, a => .annotate tag (fixed p a.2.2)

/-- The first n wires are inputs. Append pairs of NAND operands in dependency order. -/
private abbrev Gates := Array (Nat × Nat)

private def emit (n : Nat) :
    ∀ {A B}, Instruction BitOp GatesOnly A B → (A → Nat) → StateM Gates (B → Nat)
  | _, _, .action .nand, xs => fun gates =>
    (fun _ => n + gates.size, gates.push (xs 0, xs 1))
  | _, _, .compute h, _ => nomatch h

/-- Execute a branch-free program with gate numbers as wire values. -/
def circuit (p : P (Fin n) (Fin m)) (orders : Orders p := by deriveOrders) :
    Option (CircuitDescription BitOp) := do
  let (outs, gates) := ((fixed p orders).run (emit n) (fun _ => false) Fin.val).run #[]
  let src (i : Fin gates.size) (j : Fin 2) := if j == 0 then gates[i].1 else gates[i].2
  if ok : (∀ (i : Fin gates.size) j, src i j < n + i.val) ∧
      (∀ j, outs j < n + gates.size) then
    return Repeat.ofOperations (u := n) (count := gates.size) (arity := fun _ => 2)
      (fun _ => .nand) (fun i j => ⟨src i j, ok.1 i j⟩) (fun j => ⟨outs j, ok.2 j⟩)
  else none

end Verity.Dataflow.Program
