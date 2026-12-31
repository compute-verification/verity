module

public import verity.circuits.Structured

/-! Record calls as their definitions are reached. Both evaluators use this
    traversal. The specification records the entire syntax tree first. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Circuit.Program
namespace Visit
open Verity
open Verity.Program (Node Binding Code recordAnnotations)
open Verity.Dataflow (iterateM)
private abbrev Graph (Op : Nat → Type) (Tag : Type) := Dataflow.Program (Instruction Op GatesOnly) Tag
variable {Op : Nat → Type} {Tag I O : Type}
  {V : Type} {m : Type → Type} [Monad m]
  (eval : ∀ {X Y}, Instruction (Node Op) Binding X Y → (X → V) → m (Y → V))
  (choose : ∀ {Y : Type}, V → (Unit → m (Y → V)) → (Unit → m (Y → V)) → m (Y → V))

private def wrap (tag : Option Nat) (ins : Family I) (outs : Family O)
    (body : (I → V) → m (O → V)) (path : Option (List Nat) := none) (x : I → V) :
    m (O → V) := do
  let _ ← eval (.compute (.record (.enter tag path))) (x ∘ ins.get)
  let y ← body x
  let _ ← eval (.compute (.record .leave)) (y ∘ outs.get)
  return y

private def go (tag : Tag → Nat) (path : List Nat) (slot : Option Nat) :
    {I O : Type} → (p : Graph Op Tag I O) → p.Orders → (I → V) → m (O → V)
  | _, _, .prim (.action op), _, x => eval (.action (.gate op)) x
  | _, _, .prim (.compute f), _, _ => nomatch f
  | _, _, .ret w, _, x => pure (x ∘ w)
  | _, _, .let p args rest, d, x => do
    let i := slot.getD 0
    let y ← go tag (path ++ [i]) none p d.1 (x ∘ args)
    go tag path (some (i+1)) rest d.2 (Sum.elim x y)
  | _, _, .branch b y n, d, x =>
    let here := path ++ slot.toList
    choose (x b) (fun _ => go tag (here ++ [0]) none y d.2.1 x)
      (fun _ => go tag (here ++ [1]) none n d.2.2 x)
  | _, _, .scan n body, d, x =>
    let step := wrap eval none .empty .empty (go tag [] none body d)
    wrap eval none .empty .empty (iterateM (n := n) (fun _ => step))
      (some (path ++ slot.toList)) x
  | _, _, .annotate t p, d, x =>
    wrap eval (some (tag t)) ⟨_,d.1.name⟩ ⟨_,d.2.1.name⟩
      (go tag [] (some 0) p d.2.2) (some (path ++ slot.toList)) x

private def run (p : Code Op I O) (x : I → V) :=
  p.runWith eval (fun _ => choose) x

private theorem wrap_run (tag : Option Nat) (ins : Family I) (outs : Family O)
    (p : Code Op I O) (path : Option (List Nat)) :
    wrap eval tag ins outs (run eval choose p) path =
      run eval choose (Verity.Program.region tag ins outs p path) := by
  funext x
  simp only [wrap,run,Verity.Program.region,Dataflow.Program.letOp,Dataflow.Program.runWith]
  rfl

private theorem run_scan {S X Y : Type} {n : Nat} (p : Code Op (S ⊕ X) (S ⊕ Y)) :
    iterateM (n := n) (fun _ => run eval choose p) = run eval choose (.scan n p) := by
  funext x
  simp only [run,Dataflow.Program.runWith]
  rfl

private theorem correct (tag : Tag → Nat) (path : List Nat) (slot : Option Nat)
    (p : Graph Op Tag I O) (d : p.Orders) :
    go eval choose tag path slot p d =
      run eval choose (recordAnnotations.go tag path slot p d) := by
  induction p generalizing path slot with
  | prim op =>
    cases op with
    | compute f => nomatch f
    | action op => funext x; simp only [go,recordAnnotations.go,run,Dataflow.Program.runWith]
  | ret w => funext x; simp only [go,recordAnnotations.go,run,Dataflow.Program.runWith]
  | «let» p args rest hp hr =>
    funext x
    simp only [go,recordAnnotations.go,hp,hr,run,Dataflow.Program.runWith]
  | branch b y n hy hn =>
    funext x
    simp only [go,recordAnnotations.go,hy,hn,run,Dataflow.Program.runWith]
  | annotate t p hp =>
    funext x
    simp only [go,recordAnnotations.go,hp,wrap_run]
  | scan n p hp =>
    funext x
    simp only [go,recordAnnotations.go,Verity.Program.scan]
    change p.Orders at d
    simp only [hp [] none d,wrap_run,run_scan]

end Visit

open Verity.Program
open Dataflow.Program (dispatch)
variable {Op : Nat → Type} [GateCodec Op] {I O : Shape}

private def emit (I : Shape) (ports : List O.Pos) : Code Op (Fin I.width ⊕ O.Pos) (Fin 0) :=
  ((ports.map O.order.index).foldr output done).rewire (Sum.inr ∘ O.order.name)

/-- The reference circuit with calls recorded and the specified wires
    emitted in order. Use execute or unroll for path-directed traversal. -/
def close (p : Program Op I O) (ports : List O.Pos) : Verity.Program Op I.width :=
  .let (recordAnnotations id p.graph p.orders) I.order.index (emit (O := O) I ports)

section
variable {V : Type} {m : Type → Type} [Monad m]
  (eval : ∀ {X Y}, Instruction (Verity.Program.Node Op) Verity.Program.Binding X Y →
    (X → V) → m (Y → V))
  (choose : ∀ {Y : Type}, V → (Unit → m (Y → V)) → (Unit → m (Y → V)) → m (Y → V))

private def visit (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → V) :
    m (Fin 0 → V) := do
  let y ← Visit.go eval choose id [] none p.graph p.orders (x ∘ I.order.index)
  Visit.run eval choose (emit (O := O) I ports) (Sum.elim x y)

private theorem visit_eq (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → V) :
    visit eval choose p ports x = Visit.run eval choose (p.close ports) x := by
  unfold visit
  rw [Visit.correct]
  simp only [close,Visit.run,Dataflow.Program.runWith,recordAnnotations]
end

private def read (p : Program Op I O) (ports : List O.Pos) : Unroll.Result Op :=
  visit (m := Unroll.M Op) (dispatch Unroll.step record) Unroll.branch p ports Fin.val
    (fun _ h a => some (h.2.circuit,a))
    ⟨_,.start (fun _ : Fin I.width => (.constant,()))⟩

private theorem read_eq (p : Program Op I O) (ports : List O.Pos) :
    read p ports = Unroll.read (p.close ports) := by
  unfold read
  rw [visit_eq]
  rfl

/-- Recover the selected circuit and the partial assignment on tested wires. -/
def unroll (p : Program Op I O) (ports : List O.Pos) (advice : Word) :
    Option (Σ d : CircuitDescription Op, d.PartialTrace) := do
  let (c, []) ← read p ports advice | none
  return ⟨c, ← Unroll.assign c.tests advice⟩

theorem unroll_eq (p : Program Op I O) (ports : List O.Pos) (a : Word) :
    p.unroll ports a = (p.close ports).unroll a := by
  unfold unroll
  rw [read_eq]
  simp only [Verity.Program.unroll,Unroll.path]
  cases Unroll.read (p.close ports) a with
  | none => rfl
  | some v =>
    rcases v with ⟨c,s⟩
    cases s with
    | cons => rfl
    | nil => simp

variable {D : Type} [BooleanValue D] (interpret : ∀ {n}, Op n → (Fin n → D) → D)

private def start (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → Initial × D) :
    State Op D :=
  visit (m := Build Op D) (dispatch (perform interpret) record) recordBranch p ports Fin.val
    (fun _ => .done) ⟨_,.start x⟩

private theorem start_eq (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → Initial × D) :
    start interpret p ports x = Verity.Program.start interpret (p.close ports) x := by
  unfold start
  rw [visit_eq]
  rfl

/-- Execute using the structured input coordinates. Repeated output
    positions reuse their wire. An empty list records calls alone. -/
def execute (p : Program Op I O) (ports : List O.Pos) (x : I.Pos → D) :=
  ((start interpret p ports fun j => (.constant,x (I.order.name j))).feed []).map fun h => h.2.assigned

theorem execute_eq (p : Program Op I O) (ports : List O.Pos) (x : I.Pos → D) :
    p.execute interpret ports x = (p.close ports).execute interpret (x ∘ I.order.name) := by
  unfold execute
  rw [start_eq]
  rfl

end Verity.Circuit.Program
