module

public import verity.Projection
public import verity.circuits.Jump
public import verity.circuits.Definitions
import all verity.circuits.Shape

/-! Finite circuit programs. Each constructor builds the ordinary dataflow
    graph and proves that loading the compact definitions yields that graph. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Circuit
open Verity.Circuit.Program.Internal
open Verity.Program (BitOp)

/-- Operations have stable numeric codes at their given arity.
    Their interpretation is supplied only when evaluating a program. -/
class GateCodec (Op : Nat → Type) where
  id : Nat
  encode : ∀ {n}, Op n → Nat
  decode : ∀ n, Nat → Option (Op n)
  decode_encode : ∀ {n} (g : Op n), decode n (encode g) = some g

instance : GateCodec BitOp where
  id := 0
  encode _ := 0
  decode
    | 2, 0 => some .nand
    | _, _ => none
  decode_encode := by intro n g; cases g; rfl

/-- One bit per wire. The arity is part of the gate's type. -/
inductive BoolGate : Nat → Type where
  | const (b : Bool) : BoolGate 0
  | not : BoolGate 1
  | and : BoolGate 2
  | xor : BoolGate 2
  deriving DecidableEq

def BoolGate.eval : ∀ {n}, BoolGate n → (Fin n → Bool) → Bool
  | _, .const b, _ => b
  | _, .not, x => !x 0
  | _, .and, x => x 0 && x 1
  | _, .xor, x => x 0 != x 1

instance : GateCodec BoolGate where
  id := 1
  encode
    | .const b => b.toNat
    | .not => 2
    | .and => 3
    | .xor => 4
  decode
    | 0, 0 => some (.const false)
    | 0, 1 => some (.const true)
    | 1, 2 => some .not
    | 2, 3 => some .and
    | 2, 4 => some .xor
    | _, _ => none
  decode_encode := by
    intro n g
    cases g with
    | const b => cases b <;> rfl
    | _ => rfl

namespace Program
variable {Op : Nat → Type} {I O A B S X Y : Shape}

private structure Body (Op : Nat → Type) (I O : Shape) where
  graph : Dataflow.Program (Instruction Op GatesOnly) Nat I.Pos O.Pos
  orders : graph.Orders

namespace Body
private def prim {n : Nat} (op : Op n) : Body Op (.axis n) (.axis 1) :=
  ⟨.let (.prim (.action op)) id (.ret fun _ => .inr ()),((),())⟩

private def ret (w : Wiring I O) : Body Op I O :=
  w.withLookup fun f => ⟨.ret f,()⟩

private def «let» (p : Body Op A B) (w : Wiring I A) (q : Body Op (.sum I B) O) : Body Op I O :=
  w.withLookup fun f => ⟨.let p.graph f q.graph,(p.orders,q.orders)⟩

private def branch (i : I.Pos) (y n : Body Op I O) : Body Op I O :=
  ⟨.branch i y.graph n.graph,(O.order,y.orders,n.orders)⟩

private def scan (n : Nat) (step : Body Op (.sum S X) (.sum S Y)) :
    Body Op (.batch n S X) (.batch n S Y) := ⟨.scan n step.graph,step.orders⟩

private def annotate (k : Nat) (p : Body Op I O) : Body Op I O :=
  ⟨.annotate k p.graph,(I.order,O.order,p.orders)⟩
end Body

-- The loader can construct the graph or rebuild a program with a gate
-- substitution. Both use exactly the same shape and reference checks.
private structure Build (Op : Nat → Type) (F : Shape → Shape → Type 1) where
  prim : ∀ {n}, Op n → F (.axis n) (.axis 1)
  ret : ∀ {I O}, Wiring I O → F I O
  bind : ∀ {I O A B}, F A B → Wiring I A → F (.sum I B) O → F I O
  branch : ∀ {I O : Shape}, I.Pos → F I O → F I O → F I O
  scan : ∀ {S X Y} (n : Nat), F (.sum S X) (.sum S Y) → F (.batch n S X) (.batch n S Y)
  annotate : ∀ {I O}, Nat → F I O → F I O

private def buildGraph : Build Op (Body Op) :=
  ⟨Body.prim,Body.ret,Body.let,Body.branch,Body.scan,Body.annotate⟩

variable {F : Shape → Shape → Type 1}

private structure Packed (F : Shape → Shape → Type 1) where
  input : Shape
  output : Shape
  body : F input output

namespace Packed
variable (bld : Build Op F)
private def bind (xs : List Slice) : Packed F → Packed F → Option (Packed F)
  | ⟨a,b,p⟩,⟨.sum i b',o,q⟩ => do
    let some w := Wiring.read i a xs | none
    if h : b' = b then return by subst b'; exact ⟨i,o,bld.bind p w q⟩ else none
  | _,_ => none

private def choose (j : Nat) : Packed F → Packed F → Option (Packed F)
  | ⟨i,o,p⟩,⟨i',o',q⟩ =>
    if hi : i' = i then
      if ho : o' = o then
        if lt : j < i.width then some (by
          subst i' o'
          exact ⟨_,_,bld.branch (i.order.name ⟨j,lt⟩) p q⟩)
        else none
      else none
    else none

private def loop (n : Nat) : Packed F → Option (Packed F)
  | ⟨.sum s x,.sum t y,p⟩ =>
    if h : t = s then some (by subst t; exact ⟨_,_,bld.scan n p⟩) else none
  | _ => none
end Packed

variable [GateCodec Op]

private def loadRow (bld : Build Op F) (e : Nat → Option (Packed F)) : Row → Option (Packed F)
  | .prim n k => do
    let some g := GateCodec.decode (Op := Op) n k | none
    return ⟨_,_,bld.prim g⟩
  | .ret i o xs => do
    let some w := Wiring.read i o xs | none
    return ⟨i,o,bld.ret w⟩
  | .let a xs b => do Packed.bind bld xs (← e a) (← e b)
  | .branch j a b => do Packed.choose bld j (← e a) (← e b)
  | .scan n a => do Packed.loop bld n (← e a)
  | .annotate t a => do
    let ⟨i,o,p⟩ ← e a
    return ⟨i,o,bld.annotate t p⟩

private abbrev link := loadRow (Op := Op) buildGraph

private theorem link_stable : Table.Stable (link (Op := Op)) := by
  intro a b f r v keep h
  cases r with
  | prim | ret => exact h
  | «let» i _ j | branch _ i j =>
    cases hi : a[i]? <;> cases hj : a[j]? <;> simp [link,loadRow,hi,hj] at h
    simpa [Row.rename,link,loadRow,keep _ _ hi,keep _ _ hj] using h
  | scan _ i | annotate _ i =>
    cases hi : a[i]? <;> simp [link,loadRow,hi] at h
    simpa [Row.rename,link,loadRow,keep _ _ hi] using h

end Program

/-- A finite circuit program. Its definitions determine the graph and
    all interface numberings. No separate file value is needed. -/
structure Program (Op : Nat → Type) [GateCodec Op] (I O : Shape) where
  private mk ::
  private rows : Array Row
  private body : Program.Body Op I O
  private checked : Table.root Program.link rows = some ⟨I,O,body⟩

namespace Program
variable {Op : Nat → Type} [GateCodec Op] {I O A B S X Y : Shape}

/-- The ordinary graph used by the dataflow semantics. -/
def graph (p : Program Op I O) := p.body.graph
def orders (p : Program Op I O) : p.graph.Orders := p.body.orders
/-- Number of stored definitions, including the root. -/
def definitions (p : Program Op I O) := p.rows.size

def prim {n : Nat} (g : Op n) : Program Op (.axis n) (.axis 1) :=
  ⟨#[.prim n (GateCodec.encode g)],.prim g,by
    apply Table.push link (t := #[]) (vs := #[]) (by rfl)
    simp [link,loadRow,buildGraph,GateCodec.decode_encode]⟩

def ret (w : Wiring I O) : Program Op I O :=
  ⟨#[.ret I O w.slices],.ret w,by
    apply Table.push link (t := #[]) (vs := #[]) (by rfl)
    simp [link,loadRow,buildGraph,buildGraph]⟩

def «let» (p : Program Op A B) (w : Wiring I A) (q : Program Op (.sum I B) O) :
    Program Op I O :=
  ⟨Table.join p.rows q.rows (fun i j => .let i w.slices j),.let p.body w q.body,by
    apply Table.join_root link link_stable p.checked q.checked
    intro e i j hi hj
    simp [link,loadRow,buildGraph,hi,hj,Packed.bind]⟩

def branch (test : I.Pos) (y n : Program Op I O) : Program Op I O :=
  ⟨Table.join y.rows n.rows (.branch (I.order.index test).val),.branch test y.body n.body,by
    apply Table.join_root link link_stable y.checked n.checked
    intro e i j hi hj
    have h : (I.order.index test).val < I.width := Fin.isLt _
    simp [link,loadRow,buildGraph,hi,hj,Packed.choose,h,I.order.name_index]⟩

def scan (n : Nat) (p : Program Op (.sum S X) (.sum S Y)) :
    Program Op (.batch n S X) (.batch n S Y) :=
  ⟨p.rows.push (.scan n (p.rows.size-1)),.scan n p.body,by
    apply Table.extend link p.checked
    intro e h
    simp [link,loadRow,buildGraph,h,Packed.loop]⟩

def annotate (k : Nat) (p : Program Op I O) : Program Op I O :=
  ⟨p.rows.push (.annotate k (p.rows.size-1)),.annotate k p.body,by
    apply Table.extend link p.checked
    intro e h
    simp [link,loadRow,buildGraph,h]⟩

def seq (p : Program Op I A) (q : Program Op A O) : Program Op I O :=
  .let p (.id I) (.let q (.right I (.id A)) (.ret (.right _ (.id O))))

scoped infixr:80 " ≫ " => seq

@[simp] theorem graph_prim {n : Nat} (g : Op n) :
    (prim g).graph = .let (.prim (.action g)) id (.ret fun _ => .inr ()) := rfl

@[simp] theorem graph_ret (w : Wiring I O) :
    (ret (Op := Op) w).graph = .ret w.get := rfl

@[simp] theorem graph_let (p : Program Op A B) (w : Wiring I A) (q : Program Op (.sum I B) O) :
    (Program.let p w q).graph = .let p.graph w.get q.graph := rfl

@[simp] theorem graph_branch (i : I.Pos) (p q : Program Op I O) :
    (branch i p q).graph = .branch i p.graph q.graph := rfl

@[simp] theorem graph_scan (n : Nat) (p : Program Op (.sum S X) (.sum S Y)) :
    (scan n p).graph = .scan n p.graph := rfl

@[simp] theorem graph_annotate (k : Nat) (p : Program Op I O) :
    (annotate k p).graph = .annotate k p.graph := rfl

@[simp] theorem graph_seq (p : Program Op I A) (q : Program Op A O) :
    (seq p q).graph = p.graph.seq q.graph := by
  have e (X Y : Shape) : (Wiring.right X (.id Y)).get = Sum.inr := by
    funext j; simp
  have f : (Wiring.id I).get = id := by funext j; simp
  simp only [seq,graph_let,graph_ret,e,f,Dataflow.Program.seq]

private def fromRows (rs : Array Row) : Option (Program Op I O) :=
  match h : Table.root (link (Op := Op)) rs with
  | none => none
  | some ⟨i,o,g⟩ =>
    if hi : i = I then
      if ho : o = O then some (by subst i o; exact ⟨rs,g,h⟩) else none
    else none

private theorem fromRows_rows (p : Program Op I O) : fromRows p.rows = some p := by
  unfold fromRows
  split
  · rename_i h
    rw [p.checked] at h; contradiction
  · rename_i i o g h
    have eq := Option.some.inj (h.symm.trans p.checked)
    cases eq
    simp

-- Reuse the validated links to visit each definition once. The relation
-- below accounts for the shapes hidden by each intermediate row.
private inductive Same {F : Shape → Shape → Type 1}
    (R : ∀ {I O}, Body Op I O → F I O → Prop) :
    Packed (Body Op) → Packed F → Prop where
  | mk {i o} {p : Body Op i o} {q : F i o} (h : R p q) : Same R ⟨i,o,p⟩ ⟨i,o,q⟩

private theorem rebuild {F : Shape → Shape → Type 1}
    (b : Build Op F) (R : ∀ {I O}, Body Op I O → F I O → Prop)
    (hp : ∀ {n} (g : Op n), R (.prim g) (b.prim g))
    (hr : ∀ {I O} (w : Wiring I O), R (.ret w) (b.ret w))
    (hl : ∀ {I O A B} {p : Body Op A B} {q : Body Op (.sum I B) O} {p' q'}
      (w : Wiring I A), R p p' → R q q' → R (.let p w q) (b.bind p' w q'))
    (hb : ∀ {I O} {p q : Body Op I O} {p' q'} (j : I.Pos),
      R p p' → R q q' → R (.branch j p q) (b.branch j p' q'))
    (hs : ∀ {S X Y} {p : Body Op (.sum S X) (.sum S Y)} {p'} (n : Nat),
      R p p' → R (.scan n p) (b.scan n p'))
    (ht : ∀ {I O} {p : Body Op I O} {p'} (t : Nat), R p p' → R (.annotate t p) (b.annotate t p'))
    (p : Program Op I O) :
    ∃ q, Table.root (loadRow b) p.rows = some ⟨I,O,q⟩ ∧ R p.body q := by
  suffices step : ∀ e f, (∀ i x, e i = some x → ∃ y, f i = some y ∧ Same R x y) →
      ∀ r x, link e r = some x → ∃ y, loadRow b f r = some y ∧ Same R x y by
    obtain ⟨y,hy,h⟩ := Table.root_related link (loadRow b) (Same R) step p.checked
    cases h with | mk rel => exact ⟨_,hy,rel⟩
  intro e f eq r x h
  cases r with
  | prim n k =>
    cases hg : GateCodec.decode (Op := Op) n k <;> simp [link,loadRow,hg] at h
    subst x
    exact ⟨_,by simp [loadRow,hg],.mk (hp _)⟩
  | ret i o xs =>
    cases hw : Wiring.read i o xs <;> simp [link,loadRow,hw] at h
    subst x
    exact ⟨_,by simp [loadRow,hw],.mk (hr _)⟩
  | «let» i xs j =>
    cases hi : e i <;> cases hj : e j <;> simp [link,loadRow,hi,hj] at h
    obtain ⟨_,fi,@⟨a,c,u,u',hu⟩⟩ := eq _ _ hi
    obtain ⟨_,fj,@⟨z,o,v,v',hv⟩⟩ := eq _ _ hj
    cases z with
    | sum z c' =>
      cases hw : Wiring.read z a xs <;> simp [Packed.bind,hw] at h
      by_cases hc : c' = c
      · subst c'
        simp at h
        subst x
        exact ⟨_,by simp [loadRow,fi,fj,Packed.bind,hw],.mk (hl _ hu hv)⟩
      · exact (hc h.choose).elim
    | _ => simp [Packed.bind] at h
  | branch k i j =>
    cases hi : e i <;> cases hj : e j <;> simp [link,loadRow,hi,hj] at h
    obtain ⟨_,fi,@⟨a,c,u,u',hu⟩⟩ := eq _ _ hi
    obtain ⟨_,fj,@⟨a',c',v,v',hv⟩⟩ := eq _ _ hj
    by_cases ha : a' = a
    · subst a'
      by_cases hc : c' = c
      · subst c'
        by_cases hk : k < a.width
        · simp [Packed.choose,hk] at h
          subst x
          exact ⟨_,by simp [loadRow,fi,fj,Packed.choose,hk],.mk (hb _ hu hv)⟩
        · simp [Packed.choose,hk] at h
      · simp [Packed.choose,hc] at h
    · simp [Packed.choose,ha] at h
  | scan n i =>
    cases hi : e i <;> simp [link,loadRow,hi] at h
    obtain ⟨_,fi,@⟨a,c,u,u',hu⟩⟩ := eq _ _ hi
    cases a <;> cases c <;> try contradiction
    rename_i s X t Y
    by_cases he : t = s
    · subst t
      simp [Packed.loop] at h
      subst x
      exact ⟨_,by simp [loadRow,fi,Packed.loop],.mk (hs n hu)⟩
    · simp [Packed.loop,he] at h
  | annotate k i =>
    cases hi : e i <;> simp [link,loadRow,hi] at h
    obtain ⟨_,fi,@⟨a,c,u,u',hu⟩⟩ := eq _ _ hi
    cases h
    exact ⟨_,by simp [loadRow,fi],.mk (ht k hu)⟩

private def result {F : Shape → Shape → Type 1} (I O : Shape) (r : Option (Packed F)) : Option (F I O) := do
  let ⟨i,o,p⟩ ← r
  if h : i = I then
    if k : o = O then return by subst i o; exact p
    else none
  else none

private def foldRows {F : Shape → Shape → Type 1} (b : Build Op F) (p : Program Op I O) : F I O :=
  (result I O (Table.root (loadRow b) p.rows)).get (by
    obtain ⟨q,h,_⟩ := rebuild b (fun _ _ => True)
      (by intros; trivial) (by intros; trivial) (by intros; trivial)
      (by intros; trivial) (by intros; trivial) (by intros; trivial) p
    simp [h,result])

private theorem foldRows_induction {F : Shape → Shape → Type 1}
    (b : Build Op F) (R : ∀ {I O}, Body Op I O → F I O → Prop)
    (hp : ∀ {n} (g : Op n), R (.prim g) (b.prim g))
    (hr : ∀ {I O} (w : Wiring I O), R (.ret w) (b.ret w))
    (hl : ∀ {I O A B} {p : Body Op A B} {q : Body Op (.sum I B) O} {p' q'}
      (w : Wiring I A), R p p' → R q q' → R (.let p w q) (b.bind p' w q'))
    (hb : ∀ {I O} {p q : Body Op I O} {p' q'} (j : I.Pos),
      R p p' → R q q' → R (.branch j p q) (b.branch j p' q'))
    (hs : ∀ {S X Y} {p : Body Op (.sum S X) (.sum S Y)} {p'} (n : Nat),
      R p p' → R (.scan n p) (b.scan n p'))
    (ht : ∀ {I O} {p : Body Op I O} {p'} (t : Nat), R p p' → R (.annotate t p) (b.annotate t p'))
    (p : Program Op I O) :
    R p.body (p.foldRows b) := by
  obtain ⟨q,h,ok⟩ := rebuild b R hp hr hl hb hs ht p
  have e : p.foldRows b = q := Option.get_of_eq_some _ (by simp [h,result])
  rwa [e]

section
variable {Other : Nat → Type} [GateCodec Other]
  (rule : ∀ {n}, Op n → Program Other (.axis n) (.axis 1))

private def substitute : Build Op (Program Other) :=
  ⟨rule,ret,Program.let,branch,scan,annotate⟩

/-- Substitute once per stored definition. Each use still runs independently. -/
def expand (p : Program Op I O) : Program Other I O := p.foldRows (substitute rule)

variable {V : Type}

/-- Use the same one-output gate semantics on the underlying graph. -/
def interpret (eval : ∀ {n}, Op n → (Fin n → V) → V) :
    ∀ {A B}, Instruction Op GatesOnly A B → (A → V) → B → V
  | _, _, .action op, x, _ => eval op x
  | _, _, .compute w, _, _ => nomatch w

/-- Pure evaluation, with no recording or resource claims. -/
def run (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool) (p : Program Op I O) :
    (I.Pos → V) → O.Pos → V :=
  p.graph.run (m := Id) (interpret eval) test

theorem run_expand (eval : ∀ {n}, Other n → (Fin n → V) → V) (test : V → Bool)
    (p : Program Op I O) :
    (p.expand rule).run eval test = p.run (fun g x => (rule g).run eval test x 0) test := by
  let original := fun {n} (g : Op n) x => (rule g).run eval test x 0
  let R := fun {i o} (u : Body Op i o) (v : Program Other i o) =>
    v.run eval test = u.graph.run (m := Id) (interpret original) test
  change R p.body (p.foldRows (substitute rule))
  apply foldRows_induction
  · intro n g
    funext x j
    have h : j = (0 : Fin 1) := Subsingleton.elim ..
    subst j
    rfl
  · intros; rfl
  · intro i o a b p q p' q' w hp hq
    funext x
    unfold R run Dataflow.Program.run at hp hq
    simp only [substitute,run,graph_let,Body.let,Wiring.withLookup_eq,Dataflow.Program.run,Dataflow.Program.runWith,hp,hq]
  · intro i o p q p' q' j hp hq
    funext x
    unfold R run Dataflow.Program.run at hp hq
    simp only [substitute,run,graph_branch,Body.branch,Dataflow.Program.run,Dataflow.Program.runWith,hp,hq]
  · intro s x y p p' n hp
    funext z
    unfold R run Dataflow.Program.run at hp
    simp only [substitute,run,graph_scan,Body.scan,Dataflow.Program.run,Dataflow.Program.runWith,hp]
    rfl
  · intro i o p q t hp
    exact hp
end

-- Bindings reserve slots in their parent. Only the continuation waits
-- for this slot. Every independently referenced body is indexed once.
private structure Cached (Op : Nat → Type) (I O : Shape) : Type 1 where
  atSlot : Option Nat → Dataflow.CircuitIndex.Answer Op I.Pos O.Pos Nat
  wiring : Option {w : Wiring I O // ∀ slot p, atSlot slot = .ok p → p.output = Sum.inl ∘ w.get} := none

private def cache (f : Option Nat → Dataflow.CircuitIndex.Answer Op I.Pos O.Pos Nat) : Cached Op I O :=
  let first := f none
  { atSlot := fun slot => match slot with | none => first | some i => f (some i) }

omit [GateCodec Op] in
private theorem atSlot_cache (f : Option Nat → Dataflow.CircuitIndex.Answer Op I.Pos O.Pos Nat) :
    (cache (I := I) (O := O) f).atSlot = f := by funext slot; cases slot <;> rfl

private def marked (select : Nat → Bool) (t : Nat) (p : Cached Op I O) : Cached Op I O :=
  let a := p.atSlot (some 0)
  let body := Dataflow.CircuitIndex.annotate select t I.order O.order a
  { atSlot := body
    wiring := p.wiring.map fun w => ⟨w.val, by
      intro slot q h
      unfold body a at h
      cases e : p.atSlot (some 0) with
      | error => rw [e] at h; cases h
      | ok z =>
        have eq := w.property _ _ e
        rw [e] at h
        unfold Dataflow.CircuitIndex.annotate at h
        cases slot <;> cases ht : select t <;> rw [ht] at h <;> cases h <;> exact eq⟩ }

private def loop {S X Y : Shape} (n : Nat) (p : Cached Op (.sum S X) (.sum S Y)) :
    Cached Op (.batch n S X) (.batch n S Y) :=
  let result : Dataflow.CircuitIndex.Answer Op (Shape.batch n S X).Pos (Shape.batch n S Y).Pos Nat := match e : p.atSlot none with
    | .error why => .error why
    | .ok idx => Except.ok (indexScan (S := S) (X := X) (Y := Y) idx n
        (p.wiring.map fun w => ⟨w.val, w.property _ _ e⟩))
  { atSlot := fun slot => result.map (Dataflow.CircuitIndex.scope slot) }

omit [GateCodec Op] in
private theorem loop_eq {S X Y : Shape} (n : Nat) (p : Cached Op (.sum S X) (.sum S Y)) :
    (loop n p).atSlot = Dataflow.CircuitIndex.loop n (p.atSlot none) := by
  funext slot
  unfold loop
  dsimp only
  split <;> rename_i h <;> conv => rhs; rw [h]
  · rfl
  · erw [indexScan_eq]; rfl

private def index (select : Nat → Bool) : Build Op (Cached Op) where
  prim g :=
    let p := Body.prim g
    let a := p.graph.buildIndex select p.orders
    cache fun _ => a
  ret w :=
    let src := w.get
    { atSlot := fun _ => .ok ⟨.empty,.empty,Sum.inl ∘ src⟩
      wiring := some ⟨w,by intro _ _ h; cases h; rfl⟩ }
  bind p w q :=
    let a := p.atSlot none
    w.withLookup fun f => cache (Dataflow.CircuitIndex.bind a f q.atSlot)
  branch _ _ _ := cache fun _ => .error .branch
  scan := loop
  annotate := marked select


/-- Index a static circuit without expanding scans or shared calls. -/
def buildIndex (p : Program Op I O) (select : Nat → Bool := fun _ => true) :=
  (p.foldRows (index (Op := Op) select)).atSlot none

theorem buildIndex_eq (p : Program Op I O) (select : Nat → Bool) :
    p.buildIndex select = p.graph.buildIndex select p.orders := by
  let R := fun {a b} (u : Body Op a b) (v : Cached Op a b) =>
    v.atSlot = fun i => Dataflow.CircuitIndex.indexBody select i u.graph u.orders
  suffices R p.body (p.foldRows (index (Op := Op) select)) from congrFun this none
  apply foldRows_induction
  · intro n g; simp only [R,index,atSlot_cache]; rfl
  · intros; rfl
  · intro i o a b p q p' q' w hp hq
    simp only [R,index,atSlot_cache,Body.let,Wiring.withLookup_eq,Dataflow.CircuitIndex.indexBody] at *
    rw [hp,hq]
  · intros; simp only [R,index,atSlot_cache, Wiring.withLookup_eq]; rfl
  · intro s x y p p' n hp
    simp only [R,index,loop_eq,Body.scan,Dataflow.CircuitIndex.indexBody] at *
    rw [hp]
  · intro i o p p' t hp
    simp only [R,index,marked,Body.annotate,Dataflow.CircuitIndex.indexBody] at *
    rw [hp]

def calls (p : Program Op I O) (tag : Nat) :
    Except Dataflow.CircuitIndex.Unsupported (Family (Call Nat (Dataflow.CircuitIndex.Wire I.Pos))) :=
  return (← p.buildIndex (· == tag)).calls

/-- Interpret the selected annotations as placements. -/
def project? {L : Type} [DecidableEq L] (p : Program Op I O)
    (location : Nat → Option L) (inputs : I.Pos → L) (outputs : O.Pos → L) :=
  letI := O.order
  Dataflow.project? inputs outputs (p.graph.filterMapAnnotations location)
    (Dataflow.Program.Orders.filterMap location p.graph p.orders)

end Program
end Verity.Circuit
