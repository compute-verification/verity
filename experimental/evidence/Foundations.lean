/-
Hierarchy and structural queries over Core Dataflow
From experimental/ with Lean 4.34.0
  lake build +verity.Projection +verity.circuits.Program +security.Proofs.Dataflow
  lake env lean -DwarningAsError=true evidence/Foundations.lean

Read Example.layer, Example.network and Example.secondProduct first. The index
counts computed NANDs only. A label selects calls and conveys no guarantee
about their bodies. No serialization or proof-system integration is assumed.
-/
module

public import verity.Projection
public import verity.circuits.Program
public import security.Proofs.Dataflow
meta import verity.Projection
meta import verity.circuits.Program

@[expose] public section
set_option autoImplicit false
namespace Foundations
open Verity Verity.Dataflow

/-- A call keeps its body and its ordered interface together. A uniform scan
    records one shared body. The general Core loop still permits different bodies. -/
inductive Node (G : Nat → Type) : Type → Type → Type 1 where
  | gate {n : Nat} (g : G n) : Node G (Fin n) Unit
  | call {I O : Type} (ins : Numbering I) (outs : Numbering O) (name : String)
      (body : Dataflow (Node G) I O) : Node G I O
  | scan {S X : Type} (n : Nat) (body : Dataflow (Node G) (S ⊕ X) S) :
      Node G (Batch S n X) S

scoped infixr:25 " ⟶ " => Dataflow (Node Program.BitOp)
variable {G : Nat → Type} {I J O S X : Type}

def named [Numbering I] [Numbering O] (name : String) (p : Dataflow (Node G) I O) :=
  atom (Node.call inferInstance inferInstance name p)

def scan (n : Nat) (step : Dataflow (Node G) (S ⊕ X) S) :=
  atom (Node.scan n step)

/-- Core scan with no per-item outputs. -/
def carry {Op : Type → Type → Type 1} (n : Nat) (step : Dataflow Op (S ⊕ X) S) :
    Dataflow Op (Batch S n X) S :=
  let body := step ≫ (ret (Sum.elim id (Empty.elim : Empty → S)))
  (Dataflow.scan (n := n) fun _ => body) ≫ ret Sum.inl

/-- Eliminate the call boundaries for execution. Keep branches and loops. -/
abbrev Basis (G : Nat → Type) := Instruction G GatesOnly
mutual
def lowerNode : {A B : Type} → Node G A B → Dataflow (Basis G) A B
  | _, _, .gate g => atom (.action g)
  | _, _, .call _ _ _ p => lower p
  | _, _, .scan n p => carry n (lower p)

def lower : {A B : Type} → Dataflow (Node G) A B → Dataflow (Basis G) A B
  | _, _, .ret f => .ret f
  | _, _, .letOp op args rest => ((lowerNode op).rewire args).withInput ≫ lower rest
  | _, _, .cond b y n t => .cond b (lower y) (lower n) (lower t)
  | _, _, .loop b args t => .loop (fun i => lower (b i)) args (lower t)
end

theorem lower_eq_expand (p : Dataflow (Node G) I O) :
    lower p = p.expand lowerNode := by
  induction p <;> simp_all only [lower, expand]

theorem lower_comp (p : Dataflow (Node G) I J) (q : Dataflow (Node G) J O) :
    lower (p ≫ q) = lower p ≫ lower q := by
  simp only [lower_eq_expand, expand_comp]

theorem lower_named [Numbering I] [Numbering O] (s : String) (p : Dataflow (Node G) I O) :
    lower (named s p) = lower p := by
  rw [lower_eq_expand]
  simp only [named, expand_atom, lowerNode]

theorem lower_scan (n : Nat) (step : Dataflow (Node G) (S ⊕ X) S) :
    lower (scan n step) = carry n (lower step) := by
  rw [lower_eq_expand]
  simp only [scan, expand_atom, lowerNode]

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
def source (p : Layout (S ⊕ X) S) {n : Nat} (i : Fin n)
    (w : Wire (S ⊕ X)) : Wire (Batch S n X) :=
  match w with
  | .inr g => .inr (i.val * p.gates.count + g)
  | .inl (.inr x) => .inl (.inr (i,x))
  | .inl (.inl s) =>
    match i with
    | ⟨0,_⟩ => .inl (.inl s)
    | ⟨j+1,h⟩ => source p ⟨j,by omega⟩ (p.output s)
termination_by i.val

def scan (n : Nat) (p : Layout (S ⊕ X) S) : Layout (Batch S n X) S :=
  ⟨p.gates.copies n fun i => Prod.map (p.source i) (p.source i),
   p.calls.copies n fun i c => c.move (i.val * p.gates.count) (p.source i) (some i.val),
   fun s => if h : n = 0 then .inl (.inl s) else p.source ⟨n-1,by omega⟩ (p.output s)⟩

theorem scan_count (n : Nat) (step : Layout (S ⊕ X) S) :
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

/-- Static queries support straight-line graphs with named calls and uniform
    scans. Decline other control flow rather than guessing the executed arm
    or assuming that every iteration resembles the first one. -/
inductive Unsupported where
  | branch | indexedLoop
  deriving DecidableEq, Repr

mutual
def indexNode (select : String → Bool) :
    {A B : Type} → Node Program.BitOp A B → Except Unsupported (Layout A B)
  | _, _, .gate .nand => .ok ⟨.one (.inl 0, .inl 1), .empty, fun _ => .inr 0⟩
  | _, _, .call ins outs name body => do
    let p ← indexBody select 0 body
    if !select name then return p
    let c : Call _ := ⟨name, [], List.ofFn (Sum.inl ∘ ins.name),
      List.ofFn (p.output ∘ outs.name), 0, p.gates.count⟩
    return {p with calls := (Family.one c).append p.calls}
  | _, _, .scan n body => do return (← indexBody select 0 body).scan n

def indexBody (select : String → Bool) (slot : Nat) :
    {A B : Type} → (A ⟶ B) → Except Unsupported (Layout A B)
  | _, _, .ret f => .ok ⟨.empty,.empty,Sum.inl ∘ f⟩
  | _, _, .letOp op args rest => do
    return Layout.link (← indexNode select op) args slot (← indexBody select (slot + 1) rest)
  | _, _, .cond .. => .error .branch
  | _, _, .loop .. => .error .indexedLoop
end

def inspect (p : I ⟶ O) (select : String → Bool := fun _ => true) :=
  indexBody select 0 p

def calls (p : I ⟶ O) (name : String) : Except Unsupported (Family (Call I)) :=
  return (← inspect p (· == name)).calls

/- Use Core’s Boolean evaluator. Thread Unit to sequence the evaluations,
   computing each bit before giving its consumers a wire lookup function. -/
def run (p : I ⟶ O) (input : I → Bool) : O → Bool :=
  (Dataflow.run (m := StateM Unit) (fun op x => match op with
    | .action g => fun s =>
      let b := Program.BitOp.eval g x
      (fun _ => b, s)
    | .compute f => nomatch f) id (lower p) input ()).1

theorem run_comp (p : I ⟶ J) (q : J ⟶ O) (x : I → Bool) :
    run (p ≫ q) x = run q (run p x) := by
  unfold run Dataflow.run
  rw [lower_comp, foldM_comp]
  rfl

theorem run_zero (step : (S ⊕ X) ⟶ S) (x : S → Bool) (w : Fin 0 × X → Bool) :
    run (scan 0 step) (Sum.elim x w) = x := by
  unfold run Dataflow.run
  rw [lower_scan]
  unfold carry
  simp only [foldM_comp,foldM_scan,iterateM,foldM]
  rfl

theorem run_succ (step : (S ⊕ X) ⟶ S) (n : Nat) (x : S → Bool)
    (w : Fin (n+1) × X → Bool) :
    run (scan (n+1) step) (Sum.elim x w) =
    run (scan n step) (Sum.elim (run step (Sum.elim x (fun i => w (0,i))))
      (fun j => w (j.1.succ,j.2))) := by
  unfold run Dataflow.run
  rw [lower_scan, lower_scan]
  unfold carry
  simp only [foldM_comp,foldM_scan,iterateM,foldM]
  rfl

/-- Retain this definition’s name for inspection. The body determines its meaning. -/
scoped macro "dataflow " name:ident " : " sig:term " := " value:term : command =>
  `(def $name : $sig := named $(Lean.quote name.getId.toString) $value)

namespace Example
abbrev Row := Fin 2
abbrev Matrix := Fin 2 × Fin 2
abbrev Weights := Fin 2 × Matrix

theorem row_cases : ∀ j : Fin 2, j = 0 ∨ j = 1 := by decide

def pair {A : Type} (x y : A) (i : Fin 2) := if i == 0 then x else y

/- The Boolean dot product (a₀ ∧ b₀) ∨ (a₁ ∧ b₁) in three NANDs. -/
dataflow dot : (Row ⊕ Row) ⟶ Unit :=
  .letOp (.gate .nand) (pair (.inl 0) (.inr 0)) <|
  .letOp (.gate .nand) (pair (.inl (.inl 1)) (.inl (.inr 1))) <|
  .letOp (.gate .nand) (pair (.inl (.inr ())) (.inr ())) (.ret Sum.inr)

def column (j : Fin 2) : (Row ⊕ Matrix) ⟶ Unit :=
  dot.rewire (Sum.map id (fun i => (i,j)))

dataflow matmul : (Row ⊕ Matrix) ⟶ Row :=
  (column 0).withInput ≫
  ((column 1).rewire Sum.inl).withInput ≫
  ret (pair (.inl (.inr ())) (.inr ()))

dataflow layer : (Row ⊕ Weights) ⟶ Row :=
  scan 2 matmul

def network (n : Nat) := scan n layer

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
  have h : run layer = run (scan 2 matmul) := by
    unfold layer run
    rw [lower_named]
  rw [h, run_succ, run_succ, run_zero, matmul_correct, matmul_correct]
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
    rw [run_succ, layer_correct, ih, layers, tab]

/-- Both the layer number and the position inside it are zero-based. -/
def secondProduct : Except Unsupported (Option (Call (Batch Row 96 Weights))) := do
  let products ← calls (network 96) "matmul"
  return products.get? 145

/- Compare every indexed NAND and output against actual evaluation. The
   recorder follows Core's branch choice and records only executed gates. -/
structure Trace (I : Type) where
  sources : Array (Wire I × Wire I) := #[]
  values : Array Bool := #[]

def record {A B : Type} (op : Basis Program.BitOp A B)
    (x : A → Wire I × Bool) : StateM (Trace I) (B → Wire I × Bool) :=
  match op with
  | .action .nand => do
    let t ← get
    let bit := Program.BitOp.nand.eval (fun i => (x i).2)
    set (⟨t.sources.push ((x 0).1,(x 1).1), t.values.push bit⟩ : Trace I)
    return fun _ => (.inr t.values.size, bit)
  | .compute f => nomatch f

def execute (p : I ⟶ O) (x : I → Bool) :=
  (Dataflow.run record Prod.snd (lower p) (fun i => (.inl i, x i))).run {}

def agrees [DecidableEq I] [ord : Numbering O] (p : I ⟶ O) (x : I → Bool) : Bool := Id.run do
  let .ok plan := inspect p | return false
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

/-- Querying only multiplications counts both uses in every layer. -/
def counts (n : Nat) : Except Unsupported (Nat × Nat) := do
  let p ← inspect (network n) (· == "matmul")
  return (p.calls.count, p.gates.count)

theorem network_counts (n : Nat) : counts n = .ok (n * 2, n * 12) := by
  rfl

/-- Reusing a result and repeating its producer give equal answers here. -/
def nand : Row ⟶ Unit := atom (.gate .nand)
def shared : Row ⟶ Row := nand ≫ ret (fun _ => ())
def twice : Row ⟶ Row :=
  nand.withInput ≫ (nand.rewire Sum.inl).withInput ≫
    ret (pair (.inl (.inr ())) (.inr ()))

theorem same_values (x : Row → Bool) : run shared x = run twice x := by
  funext i
  rcases row_cases i with rfl | rfl <;> rfl

#guard (execute shared (fun _ => true)).2.values.size == 1
#guard (execute twice (fun _ => true)).2.values.size == 2

def optional : Row ⟶ Row := branch 0 twice (ret id)
#guard (execute optional (fun _ => false)).2.values.size == 0
#guard (execute optional (fun _ => true)).2.values.size == 2
#guard match inspect optional with | .error .branch => true | _ => false
#guard match inspect (Dataflow.map nand 3) with | .error .indexedLoop => true | _ => false

end Example
end Foundations
