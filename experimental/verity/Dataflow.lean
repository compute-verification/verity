module

/-! An ordered graph. I and O name wires. A value assignment to I has type I → V. -/

@[expose] public section
set_option autoImplicit false
namespace Verity
universe u v w

abbrev Dataflow.Batch (S : Type) (n : Nat) (X : Type) := S ⊕ (Fin n × X)

inductive Dataflow (Op : Type → Type → Type u) : Type → Type → Type (max 1 u) where
  | ret {I O} (refs : O → I) : Dataflow Op I O
  | letOp {A B I O} (op : Op A B) (args : A → I)
      (rest : Dataflow Op (I ⊕ B) O) : Dataflow Op I O
  | cond {I O} {k : Nat} (test : I) (yes no : Dataflow Op I (Fin k))
      (rest : Dataflow Op (I ⊕ Fin k) O) : Dataflow Op I O
  | loop {I O S X Y} {n : Nat}
      (body : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y))
      (args : Dataflow.Batch S n X → I)
      (rest : Dataflow Op (I ⊕ Dataflow.Batch S n Y) O) : Dataflow Op I O

namespace Dataflow
variable {Op : Type → Type → Type u} {Other : Type → Type → Type v}
  {I J O S X Y : Type} {n : Nat}

def atom (op : Op I O) : Dataflow Op I O :=
  .letOp op id (.ret Sum.inr)

def scan (body : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) :
    Dataflow Op (Batch S n X) (Batch S n Y) :=
  .loop body id (.ret Sum.inr)

def rewire {I J O : Type} (p : Dataflow Op I O) (f : I → J) : Dataflow Op J O :=
  match p with
  | .ret r => .ret (f ∘ r)
  | .letOp op a t => .letOp op (f ∘ a) (t.rewire (Sum.map f id))
  | .cond b y n t => .cond (f b) (y.rewire f) (n.rewire f) (t.rewire (Sum.map f id))
  | .loop body a t => .loop body (f ∘ a) (t.rewire (Sum.map f id))

def comp {I J O : Type} (g : Dataflow Op J O) (f : Dataflow Op I J) : Dataflow Op I O :=
  match f with
  | .ret r => g.rewire r
  | .letOp op a t => .letOp op a (g.comp t)
  | .cond b y n t => .cond b y n (g.comp t)
  | .loop body a t => .loop body a (g.comp t)

namespace Internal
def splice {I J O : Type} (f : Dataflow Op I J) (g : Dataflow Op (I ⊕ J) O) : Dataflow Op I O :=
  match f with
  | .ret r => g.rewire (Sum.elim id r)
  | .letOp op a t => .letOp op a (splice t (g.rewire (Sum.map Sum.inl id)))
  | .cond b y n t => .cond b y n (splice t (g.rewire (Sum.map Sum.inl id)))
  | .loop body a t => .loop body a (splice t (g.rewire (Sum.map Sum.inl id)))
end Internal

def withInput (f : Dataflow Op I J) : Dataflow Op I (I ⊕ J) :=
  Internal.splice f (.ret id)

def expand (rule : ∀ {A B}, Op A B → Dataflow Other A B)
    {I O : Type} (f : Dataflow Op I O) : Dataflow Other I O :=
  match f with
  | .ret r => .ret r
  | .letOp op a t => (t.expand rule).comp ((rule op).rewire a).withInput
  | .cond b y n t => .cond b (y.expand rule) (n.expand rule) (t.expand rule)
  | .loop body a t => .loop (fun i => (body i).expand rule) a (t.expand rule)

/-- A branch joins the arms wire by wire. Fixed circuits and fixed transcripts
    enumerate these wires. Their numbering can be supplied once per result type. -/
class Numbering (O : Type) where
  size : Nat
  index : O → Fin size
  name : Fin size → O
  name_index : ∀ o, name (index o) = o
  index_name : ∀ i, index (name i) = i

instance instNumberingFin {k : Nat} : Numbering (Fin k) := ⟨k, id, id, fun _ => rfl, fun _ => rfl⟩

instance instNumberingUnit : Numbering Unit := ⟨1, fun _ => 0, fun _ => (), fun _ => rfl, fun i => by omega⟩
instance instNumberingEmpty : Numbering Empty := ⟨0, Empty.elim, Fin.elim0, (fun e => nomatch e), (fun i => nomatch i)⟩
instance instNumberingBool : Numbering Bool :=
  ⟨2, fun b => if b then 1 else 0, fun i => i == 1, by intro b; cases b <;> rfl,
   by intro i; have : i = 0 ∨ i = 1 := by omega
      rcases this with h | h <;> subst i <;> rfl⟩

def branch [num : Numbering O] (test : I) (yes no : Dataflow Op I O) : Dataflow Op I O :=
  .cond test ((ret num.name).comp yes) ((ret num.name).comp no)
    (.ret (Sum.inr ∘ num.index))

/-- A scan with no carry gives each item its own inputs. -/
def mapIndexed {n : Nat} (p : Fin n → Dataflow Op X Y) :
    Dataflow Op (Fin n × X) (Fin n × Y) :=
  let body := fun i : Fin n => (show Dataflow Op (Empty ⊕ X) (Empty ⊕ Y) from
    (ret (Sum.elim Empty.elim id)).comp ((p i).rewire Sum.inr))
  (ret Sum.inr).comp ((scan body).rewire (Sum.elim Empty.elim id))

def map (p : Dataflow Op X Y) (n : Nat) : Dataflow Op (Fin n × X) (Fin n × Y) :=
  mapIndexed fun _ => p

/-- Apply a state transition at each enabled position. A prefix of k
    true bits followed by n-k false bits gives bounded repetition. -/
def repeatWhen {width : Nat} (p : Dataflow Op (Fin width) (Fin width)) (n : Nat) :
    Dataflow Op (Fin width ⊕ Fin n) (Fin width) :=
  let body : Dataflow Op (Fin width ⊕ Unit) (Fin width ⊕ Empty) :=
    .cond (.inr ()) (p.rewire Sum.inl) (.ret Sum.inl)
      (.ret (Sum.elim Sum.inr Empty.elim))
  (ret Sum.inl).comp ((scan (n := n) fun _ => body).rewire (Sum.map id Prod.fst))

def unrollLoop {S X Y : Type} :
    {n : Nat} → (Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) → Dataflow Op (Batch S n X) (Batch S n Y)
  | 0, _ => .ret (Sum.elim Sum.inl fun z => Fin.elim0 z.1)
  | n+1, p =>
    let first : Dataflow Op (Batch S (n+1) X) (S ⊕ Y) :=
      (p 0).rewire (Sum.map id (fun x => (0,x)))
    let tail := (unrollLoop (fun i => p i.succ)).rewire (J := Batch S (n+1) X ⊕ (S ⊕ Y))
      (Sum.elim (fun s => .inr (.inl s)) (fun (i,x) => .inl (.inr (i.succ,x))))
    let out : Batch S (n+1) Y → _ := Sum.elim (fun s => .inr (.inl s)) fun (i,y) =>
      Fin.cases (.inl (.inr (.inr y))) (fun j => .inr (.inr (j,y))) i
    ((ret out).comp tail.withInput).comp first.withInput

def unrollLoops {I O : Type} (p : Dataflow Op I O) : Dataflow Op I O :=
  match p with
  | .ret r => .ret r
  | .letOp op a t => .letOp op a t.unrollLoops
  | .cond b y n t => .cond b y.unrollLoops n.unrollLoops t.unrollLoops
  | .loop body a t => t.unrollLoops.comp ((unrollLoop fun i => (body i).unrollLoops).rewire a).withInput

abbrev Operation (Op : Type → Type → Type u) := Σ A, Σ B, Op A B

/-- Static inventory. A party may need to know whether either arm involves it. -/
def operations {I O : Type} (p : Dataflow Op I O) : List (Operation Op) :=
  match p with
  | .ret _ => []
  | .letOp op _ t => ⟨_, _, op⟩ :: t.operations
  | .cond _ y n t => y.operations ++ n.operations ++ t.operations
  | .loop body _ t => (List.finRange _).flatMap (fun i => (body i).operations) ++ t.operations

/-- Thread the carry once. Item results remain in input order. -/
def iterateM {m : Type → Type w} [Monad m] {V : Type} :
    {n : Nat} → (Fin n → ((S ⊕ X) → V) → m ((S ⊕ Y) → V)) → (Batch S n X → V) → m (Batch S n Y → V)
  | 0, _, x => pure <| Sum.elim (fun s => x (.inl s)) fun z => Fin.elim0 z.1
  | _+1, f, x => do
    let first ← f 0 (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)))
    let tail ← iterateM (fun i => f i.succ) (Sum.elim (fun s => first (.inl s)) fun (i,a) => x (.inr (i.succ,a)))
    return Sum.elim (fun s => tail (.inl s)) fun (i,y) =>
      -- Fin.cases uses induction and would evaluate every smaller index.
      match i with
      | ⟨0,_⟩ => first (.inr y)
      | ⟨j+1,h⟩ => tail (.inr (⟨j,Nat.lt_of_succ_lt_succ h⟩,y))

variable {V : Type} {m : Type → Type w} [Monad m]
-- Keep the result bundle behind a thunk so the interpreter can share
-- one evaluation across consumers even when the monad is Id.
variable (run : ∀ {A B}, Op A B → (A → V) → m (Thunk (B → V)))
  (choose : ∀ {k : Nat}, (Unit → List (Operation Op)) →
    V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

-- With Id, specialization can push interpretation inside each wire
-- lookup. Keep the loop generic and share the two suspended arms.
@[nospecialize] def foldM {I O : Type} (p : Dataflow Op I O) (x : I → V) : m (O → V) :=
  match p with
  | .ret r => pure (x ∘ r)
  | .letOp op a t => do
    let y ← run op (x ∘ a)
    t.foldM (Sum.elim x y.get)
  | .cond b y n t => do
    let yes := Thunk.mk fun _ => y.foldM x
    let no := Thunk.mk fun _ => n.foldM x
    let v ← choose (fun _ => y.operations ++ n.operations) (x b)
      (fun _ => yes.get) (fun _ => no.get)
    t.foldM (Sum.elim x v)
  | .loop body a t => do
    let v ← iterateM (fun i => (body i).foldM) (x ∘ a)
    t.foldM (Sum.elim x v)

end Dataflow

/-- The vocabulary used by programs and protocols with numbered inputs.
    Only actions can perform effects. Local functions may return many wires. -/
inductive Instruction (A : Nat → Type u) (W : Nat → Type → Type) :
    Type → Type → Type (max 1 u) where
  | action {n} (op : A n) : Instruction A W (Fin n) Unit
  | compute {n K} (f : W n K) : Instruction A W (Fin n) K

/-- For circuits every computation must be an explicit gate. -/
abbrev GatesOnly (_ : Nat) (_ : Type) := Empty

namespace Dataflow
variable {A : Nat → Type u} {W : Nat → Type → Type} {I J O : Type}
local notation "D" => Dataflow (Instruction A W)

/-- Append one action to a numbered scope. -/
def step {i n : Nat} (op : A n) (args : Vector (Fin i) n)
    (rest : D (Fin (i+1)) O) : D (Fin i) O :=
  .letOp (.action op) args.get (rest.rewire fun j =>
    if h : j.val < i then .inl ⟨j.val,h⟩ else .inr ())

def append {i n : Nat} (p : D (Fin i) (Fin n))
    (rest : D (Fin (i+n)) O) : D (Fin i) O :=
  (rest.rewire (Fin.addCases Sum.inl Sum.inr)).comp p.withInput

/-- Implement the actions, retaining all local computations. -/
def implement {B : Nat → Type v} (rule : ∀ {n}, A n → Dataflow (Instruction B W) (Fin n) Unit) :
    ∀ {X Y}, Instruction A W X Y → Dataflow (Instruction B W) X Y
  | _, _, .action op => rule op
  | _, _, .compute f => .atom (.compute f)

/-- An arity-preserving change of actions leaves every reference in place.
    This is the one-operation case of `expand` (see `mapActions_eq_expand`). -/
def mapActions {B : Nat → Type v} {I O : Type} (p : D I O) (f : ∀ {n}, A n → B n) :
    Dataflow (Instruction B W) I O :=
  match p with
  | .ret r => .ret r
  | .letOp (.action op) a t => .letOp (.action (f op)) a (t.mapActions f)
  | .letOp (.compute g) a t => .letOp (.compute g) a (t.mapActions f)
  | .cond b y n t => .cond b (y.mapActions f) (n.mapActions f) (t.mapActions f)
  | .loop body a t => .loop (fun i => (body i).mapActions f) a (t.mapActions f)

def action? : Operation (Instruction A W) → Option (Σ n, A n)
  | ⟨_, _, .action (n := n) op⟩ => some ⟨n, op⟩
  | ⟨_, _, .compute _⟩ => none

def actions (p : D I O) := p.operations.filterMap action?

variable {V : Type} {m : Type → Type w} [Monad m]
  (perform : ∀ {n}, A n → (Fin n → V) → m V)
  (compute : ∀ {n K}, W n K → (Fin n → V) → m (Thunk (K → V)))
  (select : ∀ {k : Nat}, (Unit → List (Σ n, A n)) → V →
    (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

def dispatch : ∀ {X Y}, Instruction A W X Y → (X → V) → m (Thunk (Y → V))
  | _, _, .action op, x => do
    let v ← perform op x
    pure (.pure fun _ => v)
  | _, _, .compute f, x => compute f x

/-- The action handler sees only the actions in either arm. -/
def foldActions (p : D I O) (x : I → V) : m (O → V) :=
  p.foldM (dispatch perform compute)
    (fun ops => select (fun _ => (ops ()).filterMap action?)) x

end Dataflow
end Verity
