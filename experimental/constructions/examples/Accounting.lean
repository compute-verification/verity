module

public import constructions.ForcedReads.Respond
public import constructions.ForcedReads.Snapshot
public import constructions.PearlPlus.MatrixWords
public import verity.circuits.Index
meta import constructions.ForcedReads.Respond
meta import constructions.PearlPlus.MatrixWords
meta import verity.circuits.Index

/-! Two local programs and the values the existing protocol checks use. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Examples.Accounting
open Verity.Dataflow Layout

namespace Product
open Common (Matrix)
open PearlPlus.Modular
open scoped Verity.Dataflow.Named
variable {m k n : Nat}

-- A rectangular product with wraparound in both the mask and the product.
example :
  let A : Matrix UInt16 1 2 := fun _ i => #v[65535,2][i]
  let B : Matrix UInt16 2 3 := fun i j => #v[#v[2,3,4],#v[1,5,2]][i][j]
  let (Y,T) := multiply (fun _ _ => 1) (fun _ _ => 2) A B
  List.ofFn (Y 0) = [0,7,0] ∧ List.ofFn (T 0) = [9,21,12] := by
  intro A B
  rw [multiply_eq]
  decide +revert

variable {Key Enc Challenge Digest : Type}
  [Layout Key] [Layout Enc] [Layout Challenge] [Layout Digest]

/-- The read supplies the right operand. Keep both responses available. -/
def readAndMultiply (C : ForcedReads.Codec Key (Matrix UInt16 k n) Enc)
    (H : Challenge → Enc → Digest) : Typed (Rounds.LocalFn Bool) String
    (Matrix UInt16 m k × Matrix UInt16 k n × Matrix UInt16 m k × Key × Enc × Challenge)
    (Matrix UInt16 m n × Matrix UInt16 m n × Digest) :=
  program (L, R, A, request) do
    let (B, d) ← ForcedReads.respond (.prim (lift (Function.uncurry C.decode)))
      (.prim (lift (Function.uncurry H))) request
    let (Y, T) ← product (L, R, A, B)
    return (Y, T, d)

theorem readAndMultiply_eq (C : ForcedReads.Codec Key (Matrix UInt16 k n) Enc)
    (H : Challenge → Enc → Digest) (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) (key : Key) (s : Challenge) :
    (readAndMultiply C H).run (m := Id) (fun op => op) id (encode (L,R,A,key,C.encode key B,s)) =
      encode (Common.matmul dot A B, (values L R A B).2, H s (C.encode key B)) := by
  have read := ForcedReads.respond_eq (G := Rounds.LocalFn Bool) (Tag := String) (fun op => op) C H
    (.prim (lift (Function.uncurry C.decode))) (.prim (lift (Function.uncurry H)))
    (fun k E => lift_encode (Function.uncurry C.decode) (k,E))
    (fun s E => lift_encode (Function.uncurry H) (s,E)) key (C.encode key B) s
  rw [C.decode_encode] at read
  unfold readAndMultiply
  refine Program.run_call read ?_ rfl
  refine Program.run_call (product_eq L R A B) ?_ ?_
  · funext i
    rcases i with y | (t | d) <;> rfl
  · funext i
    rcases i with l | (r | (a | b)) <;> rfl

end Product

namespace Read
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
  let .ok index := (batch a).inspect | return false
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

end Read
end Constructions.Examples.Accounting
