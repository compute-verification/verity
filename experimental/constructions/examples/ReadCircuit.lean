module

public import constructions.ForcedReads.Respond
public import constructions.ForcedReads.Snapshot
public import constructions.ForcedReads.Frontier
public import security.Proofs.Examples.Boolean
public import verity.circuits.Serialization
public import verity.circuits.Traversal
meta import constructions.ForcedReads.Respond
meta import constructions.ForcedReads.Frontier
meta import verity.circuits.Serialization
meta import verity.circuits.Traversal

/-! A concrete XOR circuit, its relation to the checked digests, and
    separate complexity bounds that quantify over alternative evaluators. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Examples.ReadCircuit
open Verity.Circuit Shape
open Verity.Program (BitOp)
open scoped Verity.Circuit.Program
open ForcedReads Snapshot
variable {n m : Nat}
abbrev bit := axis 1
abbrev pair := sum bit bit

def add : Program BitOp pair bit :=
  program (x, y) do
    let t ← Program.binary BitOp.nand (x, y)
    let u ← Program.binary BitOp.nand (x, t)
    let v ← Program.binary BitOp.nand (t, y)
    let z ← Program.binary BitOp.nand (u, v)
    return z

theorem add_eq (x y : Bool) :
    add.run BitOp.eval id (Sum.elim (fun _ => x) (fun _ => y)) = fun _ => x ^^ y := by
  funext i
  have e : i = 0 := Subsingleton.elim _ _
  subst i
  cases x <;> cases y <;> rfl

def codec : Codec Bool Bool Bool := ⟨xor, xor, by decide, by decide⟩

def read := Program.annotate 0 (respond add add)

theorem read_eq (k e s : Bool) :
    read.run BitOp.eval id (Sum.elim (fun _ => k) (Sum.elim (fun _ => e) (fun _ => s))) =
      Sum.elim (fun _ => codec.decode k e) (fun _ => s ^^ e) := by
  rw [read, Program.run_annotate]
  exact respond_eq (add_eq k e) (add_eq s e)

def batch (a : Fin m → Fin n) := reads a read

def inputs (state : Fin n → Bool × Bool) (s : Fin m → Bool) :
    (sum (prod (axis n) pair) (prod (axis m) bit)).Pos → Bool :=
  Sum.elim (fun (i,b) => Sum.elim (fun _ => (state i).1) (fun _ => (state i).2) b)
    (fun (i,_) => s i)

theorem batch_eq (a : Fin m → Fin n) (state : Fin n → Bool × Bool) (s : Fin m → Bool) :
    (batch a).run BitOp.eval id (inputs state s) = fun (i,b) =>
      let (key,E) := state (a i)
      Sum.elim (fun _ => key ^^ E) (fun _ => s i ^^ E) b := by
  funext ⟨i,b⟩
  let held := fun j : Fin n => Sum.elim (fun _ : Fin 1 => (state j).1) (fun _ : Fin 1 => (state j).2)
  refine (reads_eq (eval := @BitOp.eval) (test := id) a read held (fun j _ => s j) i b).trans ?_
  exact congrFun (read_eq (state (a i)).1 (state (a i)).2 (s i)) b

/-- Given the snapshot parser and verdict, every observed digest agrees
    with the second output of the program at the same occurrence. -/
theorem checked {d : Nat} {key : Bool} {x : Verity.Transfer.Reads.Draw n m}
    {a : Fin m → Fin n} {y : Verity.Bits m} {ms : List Rounds.Message} {bits : Rounds.Message}
    (seen : Observed d key x a y ms)
    (ok : Synchronous.verdict (scheme d) (schedule n m) (schedule n m).distinctSlotBits ms = true :: bits) :
    let state := fun i => (key, x.1 i)
    ∀ j, y j = (batch a).run BitOp.eval id (inputs state x.2) (j,.inr 0) := by
  intro state j
  rw [batch_eq]
  exact (Snapshot.checked seen ok).2 j

-- Check both local operations on every assignment of their three bits.
private def check {O : Shape} (p : Program BitOp (sum bit (sum bit bit)) O)
    (expected : Bool → Bool → Bool → List Bool) : Bool := Id.run do
  let some q := Program.deserialize (Op := BitOp) (I := sum bit (sum bit bit)) (O := O)
    p.serialize | return false
  let ports := List.ofFn O.order.name
  let some ⟨d,_⟩ := q.unroll ports [] | return false
  for k in [false,true] do
    for e in [false,true] do
      for s in [false,true] do
        let x := Sum.elim (fun _ : Fin 1 => k) (Sum.elim (fun _ : Fin 1 => e) (fun _ : Fin 1 => s))
        let some c := q.execute BitOp.eval ports x | return false
        unless c.advice? == some [] && d.calls == c.circuit.calls && d.size == c.circuit.size &&
            List.ofFn (Fin.val ∘ d.output) == List.ofFn (Fin.val ∘ c.circuit.output) &&
            List.ofFn (c.trace ∘ c.circuit.output) == expected k e s do return false
  return true

#guard check read fun k e s => [codec.decode k e, s ^^ e]
#guard check (rekey add add) fun k e next => [codec.encode next (codec.decode k e)]

-- Inputs 0..3 are the two (key, encoding) pairs. Inputs 4..6 are challenges.
#guard Id.run do
  let a : Fin 3 → Fin 2 := fun i => #v[1,1,0][i]
  let some p := Program.deserialize (Op := BitOp)
    (I := sum (prod (axis 2) pair) (prod (axis 3) bit)) (O := prod (axis 3) pair)
    (batch a).serialize | return false
  let .ok index := p.buildIndex | return false
  let order := (sum (prod (axis 2) pair) (prod (axis 3) bit)).order
  let wire := Sum.elim (fun i => (order.index i).val) (7 + ·)
  let expected : List Verity.Call := index.calls.toList.map fun c =>
    ⟨c.tag,c.path,7+c.start,7+c.stop,c.inputs.map wire,c.outputs.map wire⟩
  let some c := p.execute BitOp.eval [] (fun i => (order.index i).val % 2 == 0) | return false
  let some ⟨d,_⟩ := p.unroll [] [] | return false
  let [u,v,w] := d.calls | return false
  let values := List.ofFn c.trace
  return index.tiles && d.calls == expected && c.circuit.calls == expected &&
    d.unitWork == index.gates.count && d.unitWork == 24 &&
    u.inputs.toList == [2,3,4] && v.inputs.toList == [2,3,5] && w.inputs.toList == [0,1,6] &&
    (d.calls.flatMap fun call => call.outputs.toList).mapM (fun i => values[i]?) ==
      some [true,true,true,false,true,true]

-- A single block can be kept in the carry. The challenge is the only fresh wire.
def repeated (m : Nat) : Program BitOp (Shape.batch m pair bit) (prod (axis m) pair) :=
  let step : Program BitOp (sum pair bit) pair :=
    .ret (Wiring.ofFn (O := sum bit (sum bit bit)) fun
      | .inl k => .inl (.inl k)
      | .inr (.inl e) => .inl (.inr e)
      | .inr (.inr s) => .inr s) ≫ read
  step.mapWith m

/-- For one slot the compact scan agrees at every occurrence with the
    general address schedule, including the decoded block and the digest. -/
theorem repeated_eq (k e : Bool) (s : Fin m → Bool) :
    (repeated m).run BitOp.eval id
      (Sum.elim (Sum.elim (fun _ => k) (fun _ => e)) (fun (i,_) => s i)) =
      (batch (fun _ : Fin m => (0 : Fin 1))).run BitOp.eval id (inputs (fun _ => (k,e)) s) := by
  rw [batch_eq]
  funext ⟨i,b⟩
  simp only [repeated]
  erw [Program.run_mapWith, Program.run_seq]
  refine Eq.trans ?_ (congrFun (read_eq k e (s i)) b)
  apply congrArg (fun x => read.run BitOp.eval id x b)
  funext a
  rw [Program.run_ret]
  unfold Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn]
  rcases a with _ | (_ | _) <;> rfl

private def loadRepeated (m : Nat) : Option (Program BitOp (Shape.batch m pair bit) (prod (axis m) pair)) :=
  Program.deserialize (repeated m).serialize

#guard Id.run do
  let some p := loadRepeated 3 | return false
  let ports := List.ofFn (prod (axis 3) pair).order.name
  let some c := p.execute BitOp.eval ports
    (Sum.elim (Sum.elim (fun _ => true) (fun _ => false)) fun (i,_) => i.val == 1) | return false
  let some ⟨d,_⟩ := p.unroll ports [] | return false
  return d.calls == c.circuit.calls && d.calls.length == 3 &&
    List.ofFn (c.trace ∘ c.circuit.output) == [true,false,true,true,true,false]

#guard Id.run do
  let some p := loadRepeated 1000000 | return false
  let .ok calls := p.calls 0 | return false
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
