module

public import verity.circuits.Dataflow
public import security.Proofs.Foundations
meta import verity.Program
meta import verity.circuits.Dataflow

/-! A Boolean network written once. Run the program, or inspect
    the hierarchy without expanding its scans. Read Example.network,
    Example.network_correct and Example.secondProduct first. -/

@[expose] public section
set_option autoImplicit false
namespace Foundations
open Verity (Instruction GatesOnly)
open Verity.Dataflow (Batch Numbering Program)
open Verity.Dataflow.Program

abbrev Basis := Instruction Verity.Program.BitOp GatesOnly
scoped infixr:25 " ⟶ " => Program Basis String
variable {I J O S X Y : Type}

def named (name : String) (p : I ⟶ O) : I ⟶ O := p.annotate name

/- A finite family stores a cardinality and random access. Reuse Core's
   row-major numbering of pairs to jump directly to an iteration. -/
structure Family (α : Type) where
  count : Nat
  get : Fin count → α

namespace Family
variable {α β : Type}
def empty : Family α := ⟨0, Fin.elim0⟩
def one (x : α) : Family α := ⟨1, fun _ => x⟩
def get? (f : Family α) (i : Nat) : Option α :=
  if h : i < f.count then some (f.get ⟨i,h⟩) else none
def map (f : Family α) (g : α → β) : Family β := ⟨f.count, g ∘ f.get⟩
def append (a b : Family α) : Family α :=
  ⟨a.count + b.count, Fin.addCases a.get b.get⟩
def copies (f : Family α) (n : Nat) (g : Fin n → α → β) : Family β :=
  let order : Numbering (Fin n × Fin f.count) := inferInstance
  ⟨order.size, fun k => let (i,j) := order.name k; g i (f.get j)⟩

theorem copies_get (f : Family α) (n : Nat) (g : Fin n → α → β)
    (i : Fin n) (j : Fin f.count) :
    (f.copies n g).get (Numbering.index (i,j)) = g i (f.get j) := by
  simp [copies, Numbering.name_index]
end Family

/-- Inputs have typed names. Computed gate numbers start at zero. -/
abbrev Wire (I : Type) := I ⊕ Nat
structure Call (I : Type) where
  name : String
  path : List Nat
  inputs : List (Wire I)
  outputs : List (Wire I)
  start : Nat
  size : Nat
  deriving Repr, DecidableEq

def Call.gates (c : Call I) : Family Nat := ⟨c.size, fun i => c.start + i.val⟩

def Call.move (c : Call I) (offset : Nat) (f : Wire I → Wire J) (slot : Option Nat := none) : Call J :=
  let path := match slot with | none => c.path | some i => i :: c.path
  ⟨c.name, path, c.inputs.map f, c.outputs.map f, offset + c.start, c.size⟩

/-- For the NAND basis, each gate has two ordered sources. The index
    describes the static circuit, including outputs that nobody uses. -/
structure Layout (I O : Type) where
  gates : Family (Wire I × Wire I)
  calls : Family (Call I)
  output : O → Wire I

namespace Layout
variable {A B : Type}
/-- Reserve a path component for a child, even if its name is filtered out. -/
def scope (slot : Option Nat) (p : Layout I O) : Layout I O :=
  match slot with
  | none => p
  | some i => {p with calls := p.calls.map fun c => {c with path := i :: c.path}}

def link (p : Layout A B) (args : A → I) (slot : Nat)
    (t : Layout (I ⊕ B) O) : Layout I O :=
  let here : Wire A → Wire I := Sum.map args id
  let later : Wire (I ⊕ B) → Wire I :=
    Sum.elim (Sum.elim Sum.inl (here ∘ p.output)) (fun g => .inr (p.gates.count + g))
  ⟨(p.gates.map (Prod.map here here)).append (t.gates.map (Prod.map later later)),
   (p.calls.map (fun c => c.move 0 here (some slot))).append
     (t.calls.map (fun c => c.move p.gates.count later)),
   later ∘ t.output⟩

/-- Resolve only the requested source. A carry produced by a gate needs
    one backward step. A pass-through carry can require a longer walk. -/
def source (p : Layout (S ⊕ X) (S ⊕ Y)) {n : Nat} (i : Fin n)
    (w : Wire (S ⊕ X)) : Wire (Batch S n X) :=
  match w with
  | .inr g => .inr (i.val * p.gates.count + g)
  | .inl (.inr x) => .inl (.inr (i,x))
  | .inl (.inl s) =>
    match i with
    | ⟨0,_⟩ => .inl (.inl s)
    | ⟨j+1,h⟩ => source p ⟨j,by omega⟩ (p.output (.inl s))
termination_by i.val

def scan (n : Nat) (p : Layout (S ⊕ X) (S ⊕ Y)) : Layout (Batch S n X) (Batch S n Y) :=
  ⟨p.gates.copies n fun i => Prod.map (p.source i) (p.source i),
   p.calls.copies n fun i c => c.move (i.val * p.gates.count) (p.source i) (some i.val),
   Sum.elim
     (fun s => if h : n = 0 then .inl (.inl s) else p.source ⟨n-1,by omega⟩ (p.output (.inl s)))
     (fun (i,y) => p.source i (p.output (.inr y)))⟩

theorem scan_count (n : Nat) (step : Layout (S ⊕ X) (S ⊕ Y)) :
    (step.scan n).gates.count = n * step.gates.count ∧
    (step.scan n).calls.count = n * step.calls.count := ⟨rfl,rfl⟩
end Layout

/-- Resolve one call from this index. Keep every external read in NAND
    operand order. A declared input may appear repeatedly, or never. -/
def Layout.reads? (p : Layout I O) (k : Nat) : Option (List (Wire I)) := do
  let c ← p.calls.get? k
  let mut reads := []
  for g in [c.start:c.start+c.size] do
    let (a,b) ← p.gates.get? g
    for w in [a,b] do
      match w with
      | .inl _ => reads := w :: reads
      | .inr j => if j < c.start then reads := w :: reads
  return reads.reverse

/-- Check the stronger property that nonempty call intervals tile all
    computed gates in order. This test visits calls, never individual gates. -/
def Layout.tiles (p : Layout I O) : Bool := Id.run do
  let mut next := 0
  for i in [:p.calls.count] do
    let some c := p.calls.get? i | return false
    if c.start != next || c.size == 0 then return false
    next := next + c.size
  return next == p.gates.count

/-- A static index cannot name the arm taken by a data-dependent branch. -/
inductive Unsupported where
  | branch
  deriving DecidableEq, Repr

/-- A let binds its left child at the next slot. The child may then use
    the empty path. An annotation inside that child starts a new scope. -/
def indexBody (select : String → Bool) (slot : Option Nat) :
    {A B : Type} → (p : A ⟶ B) → Orders p → Except Unsupported (Layout A B)
  | _, _, .prim (.action .nand), _ => .ok ⟨.one (.inl 0, .inl 1), .empty, fun _ => .inr 0⟩
  | _, _, .prim (.compute f), _ => nomatch f
  | _, _, .ret f, _ => .ok ⟨.empty,.empty,Sum.inl ∘ f⟩
  | _, _, .let p args rest, a => do
    let i := slot.getD 0
    return Layout.link (← indexBody select none p a.1) args i
      (← indexBody select (some (i + 1)) rest a.2)
  | _, _, .branch .., _ => .error .branch
  | _, _, .scan n body, a => do
    return Layout.scope slot ((← indexBody select none body a).scan n)
  | _, _, .annotate name body, a => do
    let p ← indexBody select (some 0) body a.2.2
    if !select name then return p.scope slot
    let c : Call _ := ⟨name, [], List.ofFn (Sum.inl ∘ a.1.name),
      List.ofFn (p.output ∘ a.2.1.name), 0, p.gates.count⟩
    return Layout.scope slot {p with calls := (Family.one c).append p.calls}

def inspect (p : I ⟶ O) (select : String → Bool := fun _ => true)
    (a : Orders p := by deriveOrders) := indexBody select none p a

def calls (p : I ⟶ O) (name : String) (a : Orders p := by deriveOrders) :
    Except Unsupported (Family (Call I)) :=
  return (← inspect p (· == name) a).calls

/-- Sequence the evaluations. Capture each bit once before exposing its wire. -/
def run (p : I ⟶ O) (input : I → Bool) : O → Bool :=
  (p.run (m := StateM Unit) (fun op x => match op with
    | .action g => fun s =>
      let b := Verity.Program.BitOp.eval g x
      (fun _ => b, s)
    | .compute f => nomatch f) id input ()).1

theorem run_comp (p : I ⟶ J) (q : J ⟶ O) (x : I → Bool) :
    run (p ≫ q) x = run q (run p x) := by
  unfold run
  rw [run_seq]
  rfl

theorem run_zero (step : (S ⊕ X) ⟶ S) (x : S → Bool) (w : Fin 0 × X → Bool) :
    run (fold 0 step) (Sum.elim x w) = x := by
  unfold run
  rw [run_fold_zero]
  rfl

theorem run_succ (step : (S ⊕ X) ⟶ S) (n : Nat) (x : S → Bool)
    (w : Fin (n+1) × X → Bool) :
    run (fold (n+1) step) (Sum.elim x w) =
    run (fold n step) (Sum.elim (run step (Sum.elim x (fun i => w (0,i))))
      (fun j => w (j.1.succ,j.2))) := by
  unfold run
  rw [run_fold_succ]
  rfl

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
    run matmul (Sum.elim x w) = mul x w := by
  funext j
  have dm (a b : Bool) : (!(!a && !b)) = (a || b) := by cases a <;> cases b <;> rfl
  rcases row_cases j with rfl | rfl
  · exact dm (x 0 && w (0,0)) (x 1 && w (1,0))
  · exact dm (x 0 && w (0,1)) (x 1 && w (1,1))

theorem layer_correct (x : Row → Bool) (w : Weights → Bool) :
    run layer (Sum.elim x w) = mul (mul x (fun i => w (0,i))) (fun i => w (1,i)) := by
  change run (fold 2 matmul) (Sum.elim x w) = _
  rw [run_succ, run_succ, run_zero, matmul_correct, matmul_correct]
  rfl

/-- Mathematical recurrence, with one pair of matrices per layer. -/
def layers : (n : Nat) → (Row → Bool) → (Fin n × Weights → Bool) → Row → Bool
  | 0, x, _ => x
  | n+1, x, w =>
    let y := mul (mul x (fun i => w (0,0,i))) (fun i => w (0,1,i))
    layers n (pair (y 0) (y 1)) (fun j => w (j.1.succ,j.2))

theorem network_correct (n : Nat) (x : Row → Bool) (w : Fin n × Weights → Bool) :
    run (network n) (Sum.elim x w) = layers n x w := by
  unfold network
  induction n generalizing x with
  | zero => exact run_zero layer x w
  | succ n ih =>
    have tab (y : Row → Bool) : pair (y 0) (y 1) = y := by
      funext j
      rcases row_cases j with rfl | rfl <;> rfl
    rw [layers, tab]
    rw [run_succ, layer_correct, ih]

/-- Both the layer number and the position inside it are zero-based. -/
def secondProduct : Except Unsupported (Option (Call (Batch Row 96 Weights))) := do
  let products ← calls (network 96) "matmul"
  return products.get? 145

/- Compare every indexed NAND and output against actual evaluation. The
   recorder follows Core's branch choice and records only executed gates. -/
structure Trace (I : Type) where
  sources : Array (Wire I × Wire I) := #[]
  values : Array Bool := #[]

def record {A B : Type} (op : Basis A B)
    (x : A → Wire I × Bool) : StateM (Trace I) (B → Wire I × Bool) :=
  match op with
  | .action .nand => do
    let t ← get
    let bit := Verity.Program.BitOp.nand.eval (fun i => (x i).2)
    set (⟨t.sources.push ((x 0).1,(x 1).1), t.values.push bit⟩ : Trace I)
    return fun _ => (.inr t.values.size, bit)
  | .compute f => nomatch f

def execute (p : I ⟶ O) (x : I → Bool) :=
  (p.run record Prod.snd (fun i => (.inl i, x i))).run {}

def agrees [DecidableEq I] [ord : Numbering O] (p : I ⟶ O) (x : I → Bool)
    (a : Orders p := by deriveOrders) : Bool := Id.run do
  let .ok plan := inspect p (a := a) | return false
  let (y,t) := execute p x
  if t.sources.size != plan.gates.count then return false
  for g in [:t.sources.size] do
    if plan.gates.get? g != t.sources[g]? then return false
  let out := run p x
  return (List.finRange ord.size).all fun j =>
    let o := ord.name j
    y o == (plan.output o, out o)

private def bits (n seed : Nat) : Batch Row n Weights → Bool :=
  fun i => seed.testBit ((Numbering.index i).val % 13)

private def checkNetwork (n seed : Nat) : Bool :=
  let x := bits n seed
  let y := run (network n) x
  let z := layers n (x ∘ Sum.inl) (x ∘ Sum.inr)
  agrees (network n) x && y 0 == z 0 && y 1 == z 1

#guard [0,1,2,3,96].all fun n => [0,1,42,1234,8191].all (checkNetwork n)

private def checkCall : Bool := Id.run do
  let .ok products := calls (network 96) "matmul" | return false
  let some c := products.get? 145 | return false
  return products.count == 192 && c.start == 870 && c.size == 6 &&
    c.path == [0,72,0,0,1,0] &&
    c.inputs == [.inr 866, .inr 869, .inl (.inr (72,1,0,0)), .inl (.inr (72,1,0,1)),
      .inl (.inr (72,1,1,0)), .inl (.inr (72,1,1,1))] &&
    c.outputs == [.inr 872,.inr 875] && products.get? 192 == none

#guard checkCall

/-- The two activation wires each enter two column computations. Selecting
    both layers and their children visits the same computed gates twice. -/
private def checkBoundaries : Bool := Id.run do
  let .ok products := inspect (network 96) (· == "matmul") | return false
  let .ok layers := inspect (network 96) (· == "layer") | return false
  let .ok both := inspect (network 96) (fun s => s == "layer" || s == "matmul") | return false
  let some reads := products.reads? 145 | return false
  return products.tiles && layers.tiles && !both.tiles &&
    reads == [.inr 866, .inl (.inr (72,1,0,0)), .inr 869, .inl (.inr (72,1,1,0)),
              .inr 866, .inl (.inr (72,1,0,1)), .inr 869, .inl (.inr (72,1,1,1))]

#guard checkBoundaries

private def checkLarge (n : Nat) : Bool := Id.run do
  let .ok p := inspect (network n) (· == "matmul") | return false
  if n == 0 then return p.calls.count == 0 && p.gates.count == 0 && p.calls.get? 0 == none
  let some c := p.calls.get? (2*n - 1) | return false
  return p.gates.count == 12*n && p.calls.count == 2*n &&
    c.start == 12*n - 6 && c.outputs == [.inr (12*n-4), .inr (12*n-1)] &&
    p.gates.get? (12*n-1) == some (.inr (12*n-3), .inr (12*n-2)) &&
    p.gates.get? (12*n) == none

#guard checkLarge 0
#guard checkLarge 1000000000000

theorem products (n : Nat) : (network n).count "matmul" = n * 2 := by
  simp [network, layer, matmul, column, dot, rewire, named, fold, seq, nand, count]

/-- Querying only multiplications counts both uses in every layer. -/
def counts (n : Nat) : Except Unsupported (Nat × Nat) := do
  let p ← inspect (network n) (· == "matmul")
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

theorem same_values (x : Row → Bool) : run shared x = run twice x := by
  funext i
  rcases row_cases i with rfl | rfl <;> rfl

#guard (execute shared (fun _ => true)).2.values.size == 1
#guard (execute twice (fun _ => true)).2.values.size == 2

/-- Both arms emit gates before the shared inverter and the output selectors. -/
private def checkFixed : Bool := Id.run do
  let right : Row ⟶ Row := .let nand (fun _ => 1) (.ret (pair (.inr ()) (.inl 0)))
  let p : Row ⟶ Row := .branch 0 shared right
  let some c := p.circuit | return false
  let src := c.computedGates.map fun g => (c.sources g).map Fin.val
  if src != [[0,1],[1,1],[0,0],[0,2],[4,3],[5,6],[0,2],[4,0],[8,9]] ||
      List.ofFn (Fin.val ∘ c.output) != [7,10] then return false
  for x in [false,true] do
    for y in [false,true] do
      let outputs := c.evaluate Verity.Program.BitOp.eval (fun i => if i.val == 0 then x else y)
      if List.ofFn (outputs ∘ c.output) != List.ofFn (run p (pair x y)) then return false
  return true

#guard checkFixed

/- Both arms still execute with no outputs. There is no selector to emit. -/
#guard Id.run do
  let discard : Row ⟶ Fin 0 := .let nand id (.ret Fin.elim0)
  let some c := (branch 0 discard discard).circuit | return false
  return c.size == 4 && c.outputCount == 0

def optional : Row ⟶ Row := branch 0 twice (ret id)
#guard (execute optional (fun _ => false)).2.values.size == 0
#guard (execute optional (fun _ => true)).2.values.size == 2
#guard match inspect optional with | .error .branch => true | _ => false

/-- Running a program never enumerates its outputs, even at branch joins. -/
example (x : Nat → Bool) : run (named "shift" (.branch 0 (.ret id) (.ret Nat.succ))) x =
    if x 0 then x else x ∘ Nat.succ := by
  cases h : x 0 <;> simp [run, named, Program.run, Program.runWith, h] <;> rfl

/-- Uniform scans can emit a value at each iteration as well as the final state. -/
def running : (Unit ⊕ Unit) ⟶ (Unit ⊕ Unit) :=
  .let nand (pair (.inl ()) (.inr ())) <|
  .ret (Sum.elim Sum.inr (fun _ => .inl (.inl ())))

#guard agrees (.scan 3 running) (fun _ => true)
#guard agrees (unroll (fun i : Fin 3 => if i == 1 then .ret id else running)) (fun _ => true)

end Example
end Foundations
