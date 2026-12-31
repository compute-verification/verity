module

public import constructions.ForcedReads.Respond
public import constructions.ForcedReads.Snapshot
public import constructions.ForcedReads.Frontier
public import security.Proofs.Examples.Boolean
public import verity.circuits.Index
meta import constructions.ForcedReads.Respond
meta import constructions.ForcedReads.Frontier
meta import verity.circuits.Index

/-! A concrete XOR circuit, its relation to the checked digests, and
    separate complexity bounds that quantify over alternative evaluators. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Examples.ReadCircuit
open Verity.Dataflow Layout
open scoped Verity.Dataflow.Named
open ForcedReads Snapshot
variable {n m : Nat}
local infixr:25 " ⟶ " => Typed CircuitIndex.Basis String

def eval : ∀ {I O}, CircuitIndex.Basis I O → (I → Bool) → O → Bool
  | _, _, .action op, x => fun _ => Verity.Program.BitOp.eval op x
  | _, _, .compute f, _ => nomatch f

def nand : (Bool × Bool) ⟶ Bool :=
  Program.rewire (.prim (.action .nand)) fun i => if i == 0 then .inl () else .inr ()

def add : (Bool × Bool) ⟶ Bool :=
  program (x, y) do
    let t ← nand (x, y)
    let u ← nand (x, t)
    let v ← nand (t, y)
    let z ← nand (u, v)
    return z

theorem add_eq (x y : Bool) :
    add.run (m := Id) eval id (encode (x,y)) = encode (x ^^ y) := by
  cases x <;> cases y <;> rfl

def codec : Codec Bool Bool Bool :=
  ⟨xor, xor, by decide, by decide⟩

def batch (a : Fin m → Fin n) :
    ((Fin n → Bool × Bool) × (Fin m → Bool)) ⟶ (Fin m → Bool × Bool) :=
  reads a (.annotate "read" (respond add add))

theorem batch_eq (a : Fin m → Fin n) (state : Fin n → Bool × Bool) (s : Fin m → Bool) :
    (batch a).run (m := Id) eval id (encode (state,s)) =
      encode (A := Fin m → Bool × Bool) (fun i =>
        let (key,E) := state (a i)
        (key ^^ E, s i ^^ E)) := by
  apply reads_eq eval codec xor
  exact respond_eq eval codec xor add add add_eq add_eq

/-- Given the snapshot parser and verdict, every observed digest agrees
    with the second output of the program at the same occurrence. -/
theorem checked {d : Nat} {key : Bool} {x : Verity.Transfer.Reads.Draw n m}
    {a : Fin m → Fin n} {y : Verity.Bits m} {ms : List Rounds.Message} {bits : Rounds.Message}
    (seen : Observed d key x a y ms)
    (ok : Synchronous.verdict (scheme d) (schedule n m) (schedule n m).distinctSlotBits ms = true :: bits) :
    let state := fun i => (key, x.1 i)
    ∀ j, y j = (batch a).run (m := Id) eval id (encode (state,x.2)) (j,.inr ()) := by
  intro state j
  rw [batch_eq]
  exact (Snapshot.checked seen ok).2 j

-- Inputs 0..3 are the two (key, encoding) pairs. Inputs 4..6 are challenges.
#guard Id.run do
  let a : Fin 3 → Fin 2 := fun i => #v[1,1,0][i]
  let .ok index := (batch a).buildIndex | return false
  let wire : CircuitIndex.Wire (Wires ((Fin 2 → Bool × Bool) × (Fin 3 → Bool))) → Nat :=
    Sum.elim (fun i => (Numbering.index i).val) (7 + ·)
  let expected : List Verity.Call := index.calls.toList.map fun c =>
    ⟨0,c.path,7+c.start,7+c.stop,c.inputs.map wire,c.outputs.map wire⟩
  let body := Verity.Program.recordAnnotations (fun _ => 0) (batch a)
  let p : Verity.Program Verity.Program.BitOp 7 := .let body Numbering.index (.ret Fin.elim0)
  let some c := p.execute Verity.Program.BitOp.eval (fun i => i.val % 2 == 0) | return false
  let some ⟨d,_⟩ := p.unroll [] | return false
  let [u,v,w] := d.calls | return false
  let values := List.ofFn c.trace
  return index.tiles && d.calls == expected && c.circuit.calls == expected &&
    d.unitWork == index.gates.count && d.unitWork == 24 &&
    u.inputs.toList == [2,3,4] && v.inputs.toList == [2,3,5] && w.inputs.toList == [0,1,6] &&
    (d.calls.flatMap fun call => call.outputs.toList).mapM (fun i => values[i]?) ==
      some [true,true,true,false,true,true]

-- Inspect one occurrence without running or expanding the scan.
#guard Id.run do
  let p := batch (fun _ : Fin 1000000 => (0 : Fin 1))
  let .ok calls := p.calls "read" | return false
  let some last := calls.get? 999999 | return false
  let some (.inl (.inr (i,_))) := last.inputs.get? 2 | return false
  return calls.count == 1000000 && last.start == 8 * 999999 && i.val == 999999

end Constructions.Examples.ReadCircuit

namespace Constructions.Examples.Reads
open ForcedReads Common
open Verity ForcedReads.Masked

-- Count requests separately from distinct bits. The same gate budget
-- suffices in both cases, but one delivery suffices only for the repeat.
private def feasible {n : Nat} (addr : Fin 8 → Fin n) (work traffic : Nat) : Prop :=
  ∃ (hold : Bits n → Bits 0) (load : Bits n → Bits traffic) (E : Draw n 8 → Prop),
    (draws n 8).length < 2 * hits (draws n 8) E ∧
    (Complexity.joint (inputs 8 hold) (fun x => load x.1) ⟶[Binary.eval,E,work]
      receipts (fun _ => false) addr)

example :
    feasible (fun _ => (0 : Fin 1)) 8 1 ∧ ¬feasible (fun _ => (0 : Fin 1)) 7 8 ∧
    feasible (id : Fin 8 → Fin 8) 8 8 ∧ ¬feasible (id : Fin 8 → Fin 8) 8 7 := by
  have repeatBit := passiveFrontier (eval := @Binary.eval) (fun _ : Fin 1 => false)
    (fun _ : Fin 8 => 0) (fun i => ⟨0,Subsingleton.elim _ i⟩) 0
  have distinctBits := passiveFrontier (eval := @Binary.eval) (fun _ : Fin 8 => false)
    id (fun i => ⟨i,rfl⟩) 0
  exact ⟨(repeatBit 8 1 .add (fun _ => rfl)).mpr (by decide),
    fun h => (by decide : ¬(1 ≤ 0+8 ∧ 8 ≤ 7)) ((repeatBit 7 8 .add (fun _ => rfl)).mp h),
    (distinctBits 8 8 .add (fun _ => rfl)).mpr (by decide),
    fun h => (by decide : ¬(8 ≤ 0+7 ∧ 8 ≤ 8)) ((distinctBits 8 7 .add (fun _ => rfl)).mp h)⟩

-- If the sender may answer after seeing the challenge, zero local
-- gates suffice. Only the receiver's work is priced.
example : ∃ (hold : Bits 8 → Bits 0) (E : Draw 8 8 → Prop),
    (draws 8 8).length < 2 * hits (draws 8 8) E ∧
    (inputs 8 hold ⟶[Binary.eval,E,0,8] receipts (fun _ => false) id) :=
  (frontier (eval := @Binary.eval) _ 0 0 8 .add (fun _ => rfl)).mpr (by decide)

-- Before the read, retain three intermediate bits and compute five.
example : ∃ E : Draw 8 8 → Prop, (draws 8 8).length < 2 * hits (draws 8 8) E ∧
    (inputs 8 id ⟶[Binary.eval,E,5,3] receipts (fun _ => false) id) :=
  (encodingFrontier (n := 8) (eval := @Binary.eval) 3 5 .add (fun _ => rfl)).mpr (by decide)

-- The same toy instance works with the NAND evaluator for the lower bound.
example : Region Program.BitOp.eval (late (Toy.sloth 2)).encode Nat.xor 1 8
    ((draws 8 8).map readRun) (bound 8) :=
  region Program.BitOp.eval (Toy.sloth 2) 8

#guard bound 8 (w := 8) (s := 6) == (16384,65536)
#guard bound 8 (w := 7) (s := 8) == (32768,65536)
#guard bound 8 8 8 == (65536,65536)

end Constructions.Examples.Reads
