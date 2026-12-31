module

public import security.Proofs.Index
meta import security.Proofs.Index

/-! A Boolean network with executable checks for static and realized calls. -/
@[expose] public section
set_option autoImplicit false
namespace Foundations
open Verity (Call Instruction GatesOnly Family)
open Verity.Dataflow (Batch Numbering Program CircuitIndex recordGates evalBits_comp evalBits_zero evalBits_succ)
open Verity.Dataflow.Program
open Verity.Dataflow.CircuitIndex (Basis Wire Unsupported)
open Verity.Program (BitOp)
local infixr:25 " ⟶ " => Program (Basis Verity.Program.BitOp) String
variable {I J O S X Y : Type}

def named (name : String) (p : I ⟶ O) : I ⟶ O := p.annotate name

namespace Example
abbrev Row := Fin 2
abbrev Matrix := Fin 2 × Fin 2
abbrev Weights := Fin 2 × Matrix

theorem row_cases : ∀ j : Fin 2, j = 0 ∨ j = 1 := by decide

def pair {A : Type} (x y : A) (i : Fin 2) := if i == 0 then x else y

def nand : Row ⟶ Unit := .prim (.action .nand)

/- The Boolean dot product (a₀ ∧ b₀) ∨ (a₁ ∧ b₁) in three NANDs. -/
def dot : (Row ⊕ Row) ⟶ Unit :=
  named "dot" <|
  .let nand (pair (.inl 0) (.inr 0)) <|
  .let nand (pair (.inl (.inl 1)) (.inl (.inr 1))) <|
  .let nand (pair (.inl (.inr ())) (.inr ())) (.ret Sum.inr)

def column (j : Fin 2) : (Row ⊕ Matrix) ⟶ Unit :=
  dot.rewire (Sum.map id (fun i => (i,j)))

def matmul : (Row ⊕ Matrix) ⟶ Row :=
  named "matmul" <|
  .let (column 0) id <|
  .let (column 1) Sum.inl <|
  .ret (pair (.inl (.inr ())) (.inr ()))

def layer := fold 2 matmul |> named "layer"
def network (n : Nat) := fold n layer

def mul (x : Row → Bool) (w : Matrix → Bool) (j : Row) : Bool :=
  (x 0 && w (0,j)) || (x 1 && w (1,j))

theorem matmul_correct (x : Row → Bool) (w : Matrix → Bool) :
    evalBits BitOp.eval matmul (Sum.elim x w) = mul x w := by
  funext j
  have dm (a b : Bool) : (!(!a && !b)) = (a || b) := by cases a <;> cases b <;> rfl
  rcases row_cases j with rfl | rfl
  · exact dm (x 0 && w (0,0)) (x 1 && w (1,0))
  · exact dm (x 0 && w (0,1)) (x 1 && w (1,1))

theorem layer_correct (x : Row → Bool) (w : Weights → Bool) :
    evalBits BitOp.eval layer (Sum.elim x w) = mul (mul x (fun i => w (0,i))) (fun i => w (1,i)) := by
  change evalBits BitOp.eval (fold 2 matmul) (Sum.elim x w) = _
  rw [evalBits_succ, evalBits_succ, evalBits_zero, matmul_correct, matmul_correct]
  rfl

/-- Mathematical recurrence, with one pair of matrices per layer. -/
def layers : (n : Nat) → (Row → Bool) → (Fin n × Weights → Bool) → Row → Bool
  | 0, x, _ => x
  | n+1, x, w =>
    let y := mul (mul x (fun i => w (0,0,i))) (fun i => w (0,1,i))
    layers n (pair (y 0) (y 1)) (fun j => w (j.1.succ,j.2))

theorem network_correct (n : Nat) (x : Row → Bool) (w : Fin n × Weights → Bool) :
    evalBits BitOp.eval (network n) (Sum.elim x w) = layers n x w := by
  unfold network
  induction n generalizing x with
  | zero => exact evalBits_zero BitOp.eval layer x w
  | succ n ih =>
    have tab (y : Row → Bool) : pair (y 0) (y 1) = y := by
      funext j
      rcases row_cases j with rfl | rfl <;> rfl
    rw [layers, tab]
    rw [evalBits_succ, layer_correct, ih]

/-- Both the layer number and the position inside it are zero-based. -/
def secondProduct : Except Unsupported (Option (Call String (Wire (Batch Row 96 Weights)))) := do
  let products ← calls (network 96) "matmul"
  return products.get? 145

/- Compare every indexed NAND and output against actual evaluation. The
   recorder follows Core's branch choice and records only executed gates. -/
private def agrees [DecidableEq I] [ord : Numbering O] (p : I ⟶ O) (x : I → Bool)
    (a : Orders p := by deriveOrders) : Bool := Id.run do
  let .ok plan := buildIndex p (a := a) | return false
  let (y,t) := recordGates BitOp.eval p x
  if (t.toList.map fun g => List.ofFn g.args) != (plan.gates.toList.map fun g => List.ofFn g.args) then return false
  let out := evalBits BitOp.eval p x
  return (List.finRange ord.size).all fun j =>
    let o := ord.name j
    y o == (plan.output o, out o)

private def checkNetwork (n seed : Nat) : Bool :=
  let x : Batch Row n Weights → Bool := fun i => seed.testBit ((Numbering.index i).val % 13)
  let y := evalBits BitOp.eval (network n) x
  let z := layers n (x ∘ Sum.inl) (x ∘ Sum.inr)
  agrees (network n) x && y 0 == z 0 && y 1 == z 1

#guard [0,1,2,3,96].all fun n => [0,1,42,1234,8191].all (checkNetwork n)

-- Compare every annotated interface with the static index, including
-- nested calls, iteration paths and aliased operands. Offset the static
-- gate numbers by the two input constants of a closed program.
private def checkCalls (n : Nat) : Bool := Id.run do
  let tag := fun name : String => if name == "layer" then 0 else if name == "matmul" then 1 else 2
  let input := fun i : Batch Row n Weights => (⟨(Numbering.index i).val % 2, by omega⟩ : Fin 2)
  let wire : Wire (Batch Row n Weights) → Nat := Sum.elim (Fin.val ∘ input) (2 + ·)
  let .ok index := buildIndex (network n) | return false
  let expected : List Call := index.calls.toList.map fun c =>
    ⟨tag c.tag,c.path,2+c.start,2+c.stop,c.inputs.map wire,c.outputs.map wire⟩
  let body := Verity.Program.recordAnnotations tag (network n)
  let p : Verity.Program Verity.Program.BitOp 2 := .let body input (.ret Fin.elim0)
  let some c := p.execute Verity.Program.BitOp.eval (fun i => i == 1) | return false
  let some ⟨d,_⟩ := p.unroll [] | return false
  return c.circuit.calls == expected && d.calls == expected && d.unitWork == index.gates.count

#guard [0,1,2,3,96].all checkCalls

-- A named permutation of the request axis. Recover inputs and outputs
-- at opposite ends without allocating any of the intervening cache.
private def cache : Bool := Id.run do
  let p : (Fin 256 × Fin 80 × Fin 131072) ⟶ (Fin 256 × Fin 80 × Fin 131072) :=
    named "turn" (.ret fun (q,l,i) => (q+1,l,i))
  let .ok index := buildIndex p | return false
  let some c := index.calls.get? 0 | return false
  let order : Numbering (Fin 256 × Fin 80 × Fin 131072) := inferInstance
  let n := order.size
  if n != 256 * 80 * 131072 then return false
  let body := Verity.Program.recordAnnotations (fun _ => 1) p
  let q : Verity.Program Verity.Program.BitOp n :=
    .let body order.index (.ret Fin.elim0)
  let some ran := q.execute Verity.Program.BitOp.eval (fun _ => false) | return false
  let some ⟨d,_⟩ := q.unroll [] | return false
  let wire : Wire (Fin 256 × Fin 80 × Fin 131072) → Nat :=
    Sum.elim (Fin.val ∘ order.index) (n + ·)
  for circuit in [ran.circuit, d] do
    let [a] := circuit.calls | return false
    if a.start != n || a.stop != n || a.path != c.path then return false
    for j in [0, n-1, n] do
      if a.inputs.get? j != (c.inputs.get? j).map wire ||
         a.outputs.get? j != (c.outputs.get? j).map wire then return false
  return c.inputs.count == n && c.outputs.count == n &&
    c.inputs.get? (n-1) == some (.inl (255,79,131071)) &&
    c.outputs.get? (n-1) == some (.inl (0,79,131071)) &&
    c.outputs.get? 0 == some (.inl (1,0,0)) &&
    c.outputs.get? n == none && index.gates.count == 0

#guard cache

private def checkCall : Bool := Id.run do
  let .ok products := calls (network 96) "matmul" | return false
  let some c := products.get? 145 | return false
  return products.count == 192 && c.start == 870 && c.stop == 876 &&
    c.path == [0,72,0,0,1,0] &&
    c.inputs.toList == [.inr 866, .inr 869, .inl (.inr (72,1,0,0)), .inl (.inr (72,1,0,1)),
      .inl (.inr (72,1,1,0)), .inl (.inr (72,1,1,1))] &&
    c.outputs.toList == [.inr 872,.inr 875] && (products.get? 192).isNone

#guard checkCall

/-- The two activation wires each enter two column computations. Selecting
    both layers and their children visits the same computed gates twice. -/
private def checkBoundaries : Bool := Id.run do
  let .ok products := buildIndex (network 96) (· == "matmul") | return false
  let .ok layers := buildIndex (network 96) (· == "layer") | return false
  let .ok both := buildIndex (network 96) (fun s => s == "layer" || s == "matmul") | return false
  let some reads := products.reads? 145 | return false
  return products.tiles && layers.tiles && !both.tiles &&
    reads == [.inr 866, .inl (.inr (72,1,0,0)), .inr 869, .inl (.inr (72,1,1,0)),
              .inr 866, .inl (.inr (72,1,0,1)), .inr 869, .inl (.inr (72,1,1,1))]

#guard checkBoundaries

private def checkLarge (n : Nat) : Bool := Id.run do
  let .ok p := buildIndex (network n) (· == "matmul") | return false
  if n == 0 then return p.calls.count == 0 && p.gates.count == 0 && (p.calls.get? 0).isNone
  let some c := p.calls.get? (2*n - 1) | return false
  return p.gates.count == 12*n && p.calls.count == 2*n &&
    c.start == 12*n - 6 && c.outputs.toList == [.inr (12*n-4), .inr (12*n-1)] &&
    ((p.gates.get? (12*n-1)).map fun g => List.ofFn g.args) == some [.inr (12*n-3), .inr (12*n-2)] &&
    (p.gates.get? (12*n)).isNone

#guard checkLarge 0
#guard checkLarge 1000000000000

theorem products (n : Nat) : (network n).count "matmul" = n * 2 := by
  simp [network, layer, matmul, column, dot, rewire, named, fold, seq, nand, count]

/-- Querying only multiplications counts both uses in every layer. -/
def counts (n : Nat) : Except Unsupported (Nat × Nat) := do
  let p ← buildIndex (network n) (· == "matmul")
  return (p.calls.count, p.gates.count)

theorem network_counts (n : Nat) : counts n = .ok (n * 2, n * 12) := by
  rfl

example : (named "nand" nand).Orders := by deriveOrders

#guard Id.run do
  let .ok xs := calls (named "x" (named "x" nand)) "x" | return false
  return xs.count == 2 && (xs.get? 0).map Call.path == some [] &&
    (xs.get? 1).map Call.path == some [0]

/-- Reusing a result and repeating its producer give equal answers here. -/
def shared : Row ⟶ Row := nand ≫ ret (fun _ => ())
def twice : Row ⟶ Row :=
  .let nand id <| .let nand Sum.inl <|
  .ret (pair (.inl (.inr ())) (.inr ()))

theorem same_values (x : Row → Bool) : evalBits BitOp.eval shared x = evalBits BitOp.eval twice x := by
  funext i
  rcases row_cases i with rfl | rfl <;> rfl

#guard (recordGates BitOp.eval shared (fun _ => true)).2.size == 1
#guard (recordGates BitOp.eval twice (fun _ => true)).2.size == 2

def optional : Row ⟶ Row := branch 0 twice (ret id)
#guard (recordGates BitOp.eval optional (fun _ => false)).2.size == 0
#guard (recordGates BitOp.eval optional (fun _ => true)).2.size == 2
#guard match buildIndex optional with | .error .branch => true | _ => false

/-- Running a program never enumerates its outputs, even at branch joins. -/
example (x : Nat → Bool) : evalBits BitOp.eval (named "shift" (.branch 0 (.ret id) (.ret Nat.succ))) x =
    if x 0 then x else x ∘ Nat.succ := by
  cases h : x 0 <;> simp [evalBits, named, Program.run, Program.runWith, h] <;> rfl

/-- Uniform scans can emit a value at each iteration as well as the final state. -/
def running : (Unit ⊕ Unit) ⟶ (Unit ⊕ Unit) :=
  .let nand (pair (.inl ()) (.inr ())) <|
  .ret (Sum.elim Sum.inr (fun _ => .inl (.inl ())))

#guard agrees (.scan 3 running) (fun _ => true)
#guard agrees (scanIndexed (fun i : Fin 3 => if i == 1 then .ret id else running)) (fun _ => true)

end Example
end Foundations
