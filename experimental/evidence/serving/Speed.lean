module

public import evidence.serving.Decode
public import verity.circuits.Traversal
import all verity.circuits.Traversal

/-! Core's `execute` and `unroll` for any circuit program, without repeated walks through the wiring.

    Core reads a wire by following every wire map since it was made. Here the inputs of each named call
    and the results of each branch or call are looked up once. The results are proved equal to Core's. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Speed
open Dataflow Program

/-- Look f up once at each position. Very wide bundles are left alone. -/
@[noinline] def table {α I : Type} (o : Numbering I) (f : I → α) : Array α :=
  if o.size ≤ 65536 then Array.ofFn (f ∘ o.name) else #[]

def look {α I : Type} (o : Numbering I) (f : I → α) (t : Array α) (i : I) : α :=
  if h : (o.index i).val < t.size then t[(o.index i).val] else f i

/-- The table is an argument, so that it is built once and not on every read. -/
@[noinline] def withTable {α I β : Type} (o : Numbering I) (f : I → α) (t : Array α) (k : (I → α) → β) : β :=
  k (look o f t)

@[inline] def memo {α I β : Type} (o : Numbering I) (f : I → α) (k : (I → α) → β) : β := withTable o f (table o f) k

theorem memo_eq {α I β : Type} (o : Numbering I) (f : I → α) (k : (I → α) → β) : memo o f k = k f := by
  suffices look o f (table o f) = f by simp [memo, withTable, this]
  funext i
  unfold look table
  split <;> simp [o.name_index]

variable {Op : Nat → Type} {V : Type} {M : Type → Type} [Monad M]

abbrev Source (Op : Nat → Type) := Dataflow.Program (Instruction Op GatesOnly) Nat

/-- The results of a branch or a named call have a known order, so they can be tabulated. -/
def results {α β : Type} : {I O : Type} → (p : Source Op I O) → p.Orders → (O → α) → ((O → α) → β) → β
  | _, _, .branch .., d, f, k => memo d.1 f k
  | _, _, .annotate .., d, f, k => memo d.2.1 f k
  | _, _, .let _ _ rest, d, f, k => results rest d.2 f k
  | _, _, .prim _, _, f, k | _, _, .ret _, _, f, k | _, _, .scan .., _, f, k => k f

theorem results_eq {α β I O : Type} (p : Source Op I O) (d : p.Orders) (f : O → α) (k : (O → α) → β) :
    results p d f k = k f := by
  induction p with
  | branch | annotate => exact memo_eq _ f k
  | «let» _ _ rest _ ih => exact ih d.2 f k
  | _ => rfl

section
variable (gate : ∀ {X Y : Type}, Instruction (Node Op) Binding X Y → (X → V) → M (Y → V))
  (choose : ∀ {O : Type}, V → (Unit → M (O → V)) → (Unit → M (O → V)) → M (O → V))

/-- Core's `region`, around any evaluator. -/
def region {I O : Type} (tag : Option Nat) (ins : Family I) (outs : Family O) (p : (I → V) → M (O → V))
    (path : Option (List Nat)) (x : I → V) : M (O → V) := do
  let a ← gate (.compute (.record (.enter tag path))) (x ∘ ins.get)
  let y ← p (Sum.elim x a ∘ Sum.inl)
  let b ← gate (.compute (.record .leave)) (Sum.elim (Sum.elim x a) y ∘ (Sum.inr ∘ outs.get))
  pure (Sum.elim (Sum.elim (Sum.elim x a) y) b ∘ (Sum.inl ∘ Sum.inr))

/-- Evaluate a program as `recordAnnotations` records it. -/
def eval : {I O : Type} → (p : Source Op I O) → p.Orders → List Nat → Option Nat → (I → V) → M (O → V)
  | _, _, .prim (.action op), _, _, _, x => gate (.action (.gate op)) x
  | _, _, .prim (.compute f), _, _, _, _ => nomatch f
  | _, _, .ret w, _, _, _, x => pure (x ∘ w)
  | _, _, .let p args rest, d, path, slot, x => do
    let i := slot.getD 0
    let y ← eval p d.1 (path ++ [i]) none (x ∘ args)
    results p d.1 y fun y => eval rest d.2 path (some (i+1)) (Sum.elim x y)
  | _, _, .branch b y n, d, path, slot, x =>
    let here := path ++ slot.toList
    choose (x b) (fun _ => eval y d.2.1 (here ++ [0]) none x) (fun _ => eval n d.2.2 (here ++ [1]) none x)
  | _, _, .scan n body, d, path, slot, x =>
    region gate none .empty .empty
      (iterateM (n := n) fun _ => region gate none .empty .empty (eval body d [] none) none) (some (path ++ slot.toList)) x
  | _, _, .annotate t p, d, path, slot, x =>
    region gate (some t) ⟨_, d.1.name⟩ ⟨_, d.2.1.name⟩
      (fun x => memo d.1 x (eval p d.2.2 [] (some 0))) (some (path ++ slot.toList)) x

theorem eval_eq {I O : Type} (p : Source Op I O) (d : p.Orders) (path : List Nat) (slot : Option Nat) (x : I → V) :
    eval gate choose p d path slot x = (recordAnnotations.go id path slot p d).runWith gate (fun _ => choose) x := by
  induction p generalizing path slot with
  | prim g => cases g with
    | action op => rfl
    | compute f => exact nomatch f
  | ret w => rfl
  | «let» p args rest ihp ihr => simp only [eval, results_eq, ihp, ihr]; rfl
  | branch b y n ihy ihn => simp only [eval, ihy, ihn]; rfl
  | scan n body ih =>
    have e : eval gate choose body d [] none = _ := funext (ih d [] none)
    simp only [eval, e]; rfl
  | annotate t p ih => simp only [eval, memo_eq, ih]; rfl
end

section
variable [Circuit.GateCodec Op] {I O : Circuit.Shape}
  (perform : ∀ {n}, Node Op n → (Fin n → V) → M V)
  (compute : ∀ {n K}, Binding n K → (Fin n → V) → M (Thunk (K → V)))
  (choose : ∀ {O : Type}, V → (Unit → M (O → V)) → (Unit → M (O → V)) → M (O → V))

def fold (p : Circuit.Program Op I O) (outs : List O.Pos) (x : Fin I.width → V) : M (Fin 0 → V) := do
  let y ← eval (Dataflow.Program.dispatch perform compute) choose p.graph p.orders [] none (x ∘ I.order.index)
  memo O.order y fun y => (((outs.map O.order.index).foldr output done).rewire (Sum.inr ∘ O.order.name)).runWith
    (Dataflow.Program.dispatch perform compute) (fun _ => choose) (Sum.elim x y)

theorem fold_eq (p : Circuit.Program Op I O) (outs : List O.Pos) (x : Fin I.width → V) :
    fold perform compute choose p outs x = (p.close outs).foldActions perform compute (fun _ => choose) x := by
  simp only [fold, memo_eq, eval_eq]; rfl
end

section
variable [Circuit.GateCodec Op] {I O : Circuit.Shape} [BooleanValue V] (p : Circuit.Program Op I O) (outs : List O.Pos)

def execute (value : ∀ {k}, Op k → (Fin k → V) → V) (x : I.Pos → V) : Option (Computation Op V) :=
  ((fold (perform value) record recordBranch p outs Fin.val (fun _ => State.done)
    ⟨_, .start fun i => (.constant, x (I.order.name i))⟩).feed []).map fun h => h.2.assigned

theorem execute_eq (value : ∀ {k}, Op k → (Fin k → V) → V) (x : I.Pos → V) :
    execute p outs value x = p.execute value outs x := by
  rw [Circuit.Program.execute_eq]
  simp only [execute, fold_eq]; rfl

def unroll (a : Word) : Option (Σ d : CircuitDescription Op, d.PartialTrace) :=
  let path := match fold (M := Unroll.M Op) Unroll.step record Unroll.branch p outs Fin.val
      (fun _ h a => some (h.2.circuit, a)) ⟨_, .start fun _ : Fin I.width => (.constant, ())⟩ a with
    | some (d, []) => some d
    | _ => none
  path.bind fun d => (Unroll.assign d.tests a).bind fun f => some ⟨d, f⟩

theorem unroll_eq (a : Word) : unroll p outs a = p.unroll outs a := by
  rw [Circuit.Program.unroll_eq]
  simp only [unroll, fold_eq, Program.unroll, Unroll.path, Unroll.read]
  generalize Dataflow.Program.foldActions (m := Unroll.M Op) _ _ _ (p.close outs) _ _ _ _ = r
  rcases r with _ | ⟨d, _ | _⟩ <;> rfl

def walk {σ : Type} (known : ∀ {k}, Op k → (Fin k → Option V) → Option V) (next : Serving.Source Op V σ)
    (pub : Fin I.width → Option V) (s : σ) : Option (Word × σ) :=
  Serving.Seen.word (fold (M := Serving.Walk Op V σ) (Serving.walkGate known) Serving.walkRecord (Serving.walkBranch next)
    p outs Fin.val (Serving.Seen.start pub, s))

theorem walk_eq {σ : Type} (known : ∀ {k}, Op k → (Fin k → Option V) → Option V) (next : Serving.Source Op V σ)
    (pub : Fin I.width → Option V) (s : σ) :
    walk p outs known next pub s = Serving.walk known next (p.close outs) pub s := by
  simp only [walk, fold_eq]; rfl
end
end Verity.Speed
