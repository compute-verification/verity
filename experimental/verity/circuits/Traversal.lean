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
open Verity.Dataflow (iterateM Numbering)

/-- Look f up once at each position. Very wide bundles are left alone. -/
@[noinline] private def table {α I : Type} (o : Numbering I) (f : I → α) : Array α :=
  if o.size ≤ 65536 then Array.ofFn (f ∘ o.name) else #[]

private def look {α I : Type} (o : Numbering I) (f : I → α) (t : Array α) (i : I) : α :=
  if h : (o.index i).val < t.size then t[(o.index i).val] else f i

/-- The table is an argument, so that it is built once and not on every read. -/
@[noinline] private def withTable {α I β : Type} (o : Numbering I) (f : I → α) (t : Array α) (k : (I → α) → β) : β :=
  k (look o f t)

@[inline] private def memo {α I β : Type} (o : Numbering I) (f : I → α) (k : (I → α) → β) : β := withTable o f (table o f) k

private theorem memo_eq {α I β : Type} (o : Numbering I) (f : I → α) (k : (I → α) → β) : memo o f k = k f := by
  suffices look o f (table o f) = f by simp [memo, withTable, this]
  funext i
  unfold look table
  split <;> simp [o.name_index]

variable {Op : Nat → Type} {Tag I O : Type}
  {V : Type} {m : Type → Type} [Monad m]
  (eval : ∀ {X Y}, Instruction (Node Op) Binding X Y → (X → V) → m (Y → V))
  (choose : ∀ {Y : Type}, V → (Unit → m (Y → V)) → (Unit → m (Y → V)) → m (Y → V))

/-- The results of a branch or a named call have a known order, so they can be tabulated. -/
private def results {α β : Type} : {I O : Type} → (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) → p.Orders → (O → α) → ((O → α) → β) → β
  | _, _, .branch .., d, f, k => memo d.1 f k
  | _, _, .annotate .., d, f, k => memo d.2.1 f k
  | _, _, .let _ _ rest, d, f, k => results rest d.2 f k
  | _, _, .prim _, _, f, k | _, _, .ret _, _, f, k | _, _, .scan .., _, f, k => k f

private theorem results_eq {α β I O : Type} (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) (d : p.Orders) (f : O → α) (k : (O → α) → β) :
    results p d f k = k f := by
  induction p with
  | branch | annotate => exact memo_eq _ f k
  | «let» _ _ rest _ ih => exact ih d.2 f k
  | _ => rfl

private def wrap (tag : Option Nat) (ins : Family I) (outs : Family O)
    (body : (I → V) → m (O → V)) (path : Option (List Nat) := none) (x : I → V) :
    m (O → V) := do
  let _ ← eval (.compute (.record (.enter tag path))) (x ∘ ins.get)
  let y ← body x
  let _ ← eval (.compute (.record .leave)) (y ∘ outs.get)
  return y

private def go (tag : Tag → Nat) (path : List Nat) (slot : Option Nat) :
    {I O : Type} → (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) → p.Orders → (I → V) → m (O → V)
  | _, _, .prim (.action op), _, x => eval (.action (.gate op)) x
  | _, _, .prim (.compute f), _, _ => nomatch f
  | _, _, .ret w, _, x => pure (x ∘ w)
  | _, _, .let p args rest, d, x => do
    let i := slot.getD 0
    let y ← go tag (path ++ [i]) none p d.1 (x ∘ args)
    results p d.1 y fun y => go tag path (some (i+1)) rest d.2 (Sum.elim x y)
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
      (fun x => memo d.1 x (go tag [] (some 0) p d.2.2)) (some (path ++ slot.toList)) x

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
    (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) (d : p.Orders) :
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
    simp only [go,recordAnnotations.go,results_eq,hp,hr,run,Dataflow.Program.runWith]
  | branch b y n hy hn =>
    funext x
    simp only [go,recordAnnotations.go,hy,hn,run,Dataflow.Program.runWith]
  | annotate t p hp =>
    funext x
    simp only [go,recordAnnotations.go,memo_eq,hp,wrap_run]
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
  (perform : ∀ {n}, Node Op n → (Fin n → V) → m V)
  (compute : ∀ {n K}, Binding n K → (Fin n → V) → m (Thunk (K → V)))
  (choose : ∀ {Y : Type}, V → (Unit → m (Y → V)) → (Unit → m (Y → V)) → m (Y → V))

/-- Run the chosen handlers on reached gates and call boundaries. -/
def traverse (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → V) :
    m (Fin 0 → V) := do
  let y ← Visit.go (dispatch perform compute) choose id [] none p.graph p.orders (x ∘ I.order.index)
  Visit.memo O.order y fun y =>
    Visit.run (dispatch perform compute) choose (emit (O := O) I ports) (Sum.elim x y)

/-- Caching and recording calls as they are reached preserve every handler effect. -/
theorem traverse_eq (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → V) :
    traverse perform compute choose p ports x =
      (p.close ports).foldActions perform compute (fun _ => choose) x := by
  simp only [traverse, Visit.memo_eq, Visit.correct]
  rfl
end

private def read (p : Program Op I O) (ports : List O.Pos) : Unroll.Result Op :=
  traverse (m := Unroll.M Op) Unroll.step record Unroll.branch p ports Fin.val
    (fun _ h a => some (h.2.circuit,a))
    ⟨_,.start (fun _ : Fin I.width => (.constant,()))⟩

private theorem read_eq (p : Program Op I O) (ports : List O.Pos) :
    read p ports = Unroll.read (p.close ports) := by
  unfold read
  rw [traverse_eq]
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

namespace Cached

/-- Inputs stay a function, since an interface may have billions of wires. -/
private def look {w n : Nat} (inputs : Fin w → D) (values : Array D) (size : w + values.size = n) (i : Fin n) : D :=
  if h : i.val < w then inputs ⟨i.val,h⟩ else values[i.val - w]

/-- A history beside an array of the values made since it started.
    History.value walks back through every later gate on each read. -/
private structure Table (Op : Nat → Type) (D : Type) where
  now : Verity.Program.Snapshot Op D
  width : Nat
  inputs : Fin width → D
  values : Array D
  size_eq : width + values.size = now.1
  value_eq : ∀ i, look inputs values size_eq i = now.2.value i

private def Table.read (c : Table Op D) (i : Fin c.now.1) : D := look c.inputs c.values c.size_eq i

omit [GateCodec Op] [BooleanValue D] in
private theorem Table.read_eq (c : Table Op D) : c.read = c.now.2.value := funext c.value_eq

omit [BooleanValue D] in
private theorem constant {n : Nat} {i j : Fin n} (e : i = j) (v : D) : v = Eq.rec (motive := fun _ _ => D) v e := by
  cases e
  rfl

private def Table.apply {a : Nat} (c : Table Op D) (g : Op a) (args : Fin a → Fin c.now.1) (v : D) : Table Op D where
  now := ⟨_,c.now.2.apply g args v⟩
  width := c.width
  inputs := c.inputs
  values := c.values.push v
  size_eq := by have := c.size_eq; simp only [Array.size_push]; omega
  value_eq i := by
    have h := c.size_eq
    simp only [History.value,snoc,look,Array.getElem_push]
    by_cases hi : i.val < c.now.1
    · rw [dite_eq_left (c := i.val < c.now.1) hi, ← c.value_eq ⟨i.val,hi⟩]
      simp only [look]
      split
      · rfl
      · rw [dite_eq_left (by omega)]
    · rw [dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_right hi]
      exact constant _ v

/-- The same values after an event that makes no wire. -/
private def Table.keep (c : Table Op D) (h : History Op D c.now.1) (e : h.value = c.now.2.value) : Table Op D where
  now := ⟨_,h⟩
  width := c.width
  inputs := c.inputs
  values := c.values
  size_eq := c.size_eq
  value_eq i := by rw [e]; exact c.value_eq i

private abbrev Result (Op : Nat → Type) (D : Type) := Option (Computation Op D)

private def M (Op : Nat → Type) (D α : Type) := (α → Table Op D → Result Op D) → Table Op D → Result Op D

private instance : Monad (M Op D) where
  pure x := fun k => k x
  bind p f := fun k => p fun x => f x k

private def finish (q : State Op D) : Result Op D := (q.feed []).map fun h => h.2.assigned

private def step {a : Nat} (op : Node Op a) (w : Fin a → Nat) : M Op D Nat :=
  fun k c =>
    match op with
    | .input _ => none
    | .gate g =>
      if ok : ∀ i, w i < c.now.1 then
        let src := fun i => (⟨w i,ok i⟩ : Fin c.now.1)
        let v := interpret g (c.read ∘ src)
        k c.now.1 (c.apply g src v)
      else none
    | .output =>
      if ok : w 0 < c.now.1 then k (w 0) (c.keep (c.now.2.emit ⟨w 0,ok⟩) rfl) else none

private def note {K : Type} {n : Nat} (binding : Binding n K) (w : Fin n → Nat) : M Op D (Thunk (K → Nat)) :=
  match binding with
  | .record b => fun k c => k (Thunk.mk fun _ => Empty.elim) (c.keep (c.now.2.mark b ⟨_,w⟩) rfl)

private def branch {Y : Type} (i : Nat) (yes no : Unit → M Op D (Y → Nat)) : M Op D (Y → Nat) :=
  fun k c =>
    if ok : i < c.now.1 then
      match BooleanValue.read? (c.read ⟨i,ok⟩) with
      | some b => (if b then yes () else no ()) k (c.keep (c.now.2.test ⟨i,ok⟩) rfl)
      | none => none
    else none

/-- The two evaluators agree whenever what follows them does. -/
private def Agree {α : Type} (p : M Op D α) (q : Build Op D α) : Prop :=
  ∀ k l, (∀ a c, k a c = finish (l a c.now)) → ∀ c, p k c = finish (q l c.now)

omit [GateCodec Op] [BooleanValue D] in
private theorem Agree.pure {α : Type} (a : α) : Agree (Pure.pure a : M Op D α) (Pure.pure a) :=
  fun _ _ h c => h a c

omit [GateCodec Op] [BooleanValue D] in
private theorem Agree.bind {α β : Type} {p : M Op D α} {q : Build Op D α} {f : α → M Op D β} {g : α → Build Op D β}
    (h : Agree p q) (hf : ∀ a, Agree (f a) (g a)) : Agree (p >>= f) (q >>= g) :=
  fun k l e c => h _ _ (fun a c => hf a k l e c) c

omit [GateCodec Op] [BooleanValue D] in
private theorem step_agree {a : Nat} (op : Node Op a) (w : Fin a → Nat) :
    Agree (step interpret op w) (perform interpret op w) := by
  intro k l h c
  cases op with
  | input s => cases s <;> rfl
  | gate g =>
    simp only [step,perform]
    split
    · rw [h]
      simp only [Table.apply]
      rw [c.read_eq]
    · rfl
  | output =>
    simp only [step,perform]
    split
    · rw [h]; rfl
    · rfl

omit [GateCodec Op] [BooleanValue D] in
private theorem note_agree {K : Type} {n : Nat} (b : Binding n K) (w : Fin n → Nat) :
    Agree (note b w : M Op D _) (record b w) := by
  intro k l h c
  cases b
  exact h _ _

omit [GateCodec Op] in
private theorem branch_agree {Y : Type} (i : Nat) {y n : Unit → M Op D (Y → Nat)} {y' n' : Unit → Build Op D (Y → Nat)}
    (hy : Agree (y ()) (y' ())) (hn : Agree (n ()) (n' ())) : Agree (branch i y n) (recordBranch i y' n') := by
  intro k l h c
  simp only [branch,recordBranch]
  split
  · rename_i ok
    rw [c.read_eq]
    cases BooleanValue.read? (c.now.2.value ⟨i,ok⟩) with
    | none => rfl
    | some b =>
      cases b
      · exact hn k l h _
      · exact hy k l h _
  · rfl

omit [GateCodec Op] [BooleanValue D] in
private theorem iterate_agree {S X Y : Type} : {n : Nat} →
    (f : Fin n → (S ⊕ X → Nat) → M Op D (S ⊕ Y → Nat)) → (g : Fin n → (S ⊕ X → Nat) → Build Op D (S ⊕ Y → Nat)) →
    (∀ i x, Agree (f i x) (g i x)) → ∀ x, Agree (Dataflow.iterateM f x) (Dataflow.iterateM g x)
  | 0, _, _, _, _ => .pure _
  | _+1, _, _, h, _ => (h _ _).bind fun _ => (iterate_agree _ _ (fun i => h i.succ) _).bind fun _ => .pure _

omit [GateCodec Op] in
private theorem agree {I O : Type} (p : Code Op I O) (x : I → Nat) :
    Agree (p.foldActions (step interpret) note (fun _ => branch) x)
      (p.foldActions (perform interpret) record (fun _ => recordBranch) x) := by
  unfold Dataflow.Program.foldActions
  induction p with
  | prim op =>
    cases op with
    | action op => exact (step_agree interpret op x).bind fun _ => .pure _
    | compute f => exact (note_agree f x).bind fun _ => .pure _
  | ret w => exact .pure _
  | «let» p args rest hp hr => exact (hp _).bind fun _ => hr _
  | branch b y n hy hn => exact branch_agree (y := fun _ => _) (n := fun _ => _) (y' := fun _ => _) (n' := fun _ => _) _ (hy x) (hn x)
  | scan n p hp => exact iterate_agree _ _ (fun _ => hp) x
  | annotate t p hp => exact hp x

end Cached

/-- Execute using the structured input coordinates. Repeated output
    positions reuse their wire. An empty list records calls alone. -/
def execute (p : Program Op I O) (ports : List O.Pos) (x : I.Pos → D) : Option (Computation Op D) :=
  let inputs := x ∘ I.order.name
  traverse (m := Cached.M Op D) (Cached.step interpret) Cached.note Cached.branch p ports Fin.val
    (fun _ c => some ⟨c.now.2.circuit,c.read⟩)
    ⟨⟨_,.start fun i => (.constant,inputs i)⟩,_,inputs,#[],rfl,fun i => by simp [Cached.look,History.value]⟩

theorem execute_eq (p : Program Op I O) (ports : List O.Pos) (x : I.Pos → D) :
    p.execute interpret ports x = (p.close ports).execute interpret (x ∘ I.order.name) := by
  unfold execute
  rw [traverse_eq]
  refine (Cached.agree interpret (p.close ports) Fin.val _ (fun _ => .done) ?_ _).trans ?_
  · intro _ c
    simp only [Cached.Table.read_eq]
    rfl
  · rfl

end Verity.Circuit.Program
