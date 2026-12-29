set_option autoImplicit false
namespace Verity
universe u w

abbrev Dataflow.Batch (S : Type) (n : Nat) (X : Type) := S ⊕ (Fin n × X)

/-- Every reference is in scope. A conditional binds the outputs of
    its selected branch once before continuing with a shared suffix. -/
inductive Dataflow (Op : Nat → Type u) (W : Nat → Type → Type) : Type → Type → Type (max 1 u) where
  | ret {I O} (refs : O → I) : Dataflow Op W I O
  | apply {I O n} (op : Op n) (args : Fin n → I)
      (rest : Dataflow Op W (I ⊕ Unit) O) : Dataflow Op W I O
  /-- Share all outputs of one local computation. It cannot request
      private inputs or emit messages. Use GatesOnly to exclude local work. -/
  | letMany {I O n k} (f : W n k) (args : Fin n → I)
      (rest : Dataflow Op W (I ⊕ k) O) : Dataflow Op W I O
  | cond {I O} {k : Nat} (test : I) (yes no : Dataflow Op W I (Fin k))
      (rest : Dataflow Op W (I ⊕ Fin k) O) : Dataflow Op W I O

  /-- Each indexed body reads one item and the carry. With an empty
      carry no iteration can reference a sibling's results. -/
  | loop {I O S X Y : Type} {n : Nat}
      (body : Fin n → Dataflow Op W (S ⊕ X) (S ⊕ Y))
      (args : Dataflow.Batch S n X → I)
      (rest : Dataflow Op W (I ⊕ Dataflow.Batch S n Y) O) : Dataflow Op W I O

/-- For circuits every computation must be an explicit gate. -/
abbrev GatesOnly (_ : Nat) (_ : Type) := Empty

namespace Dataflow
variable {Op : Nat → Type u} {W : Nat → Type → Type} {I J O S X Y : Type}

/-- Change the operation vocabulary without changing the wiring or control flow. -/
def mapOps {Other : Nat → Type u} {I O : Type} (p : Dataflow Op W I O)
    (f : ∀ {n}, Op n → Other n) : Dataflow Other W I O :=
  match p with
  | .ret refs => .ret refs
  | .apply op args rest => .apply (f op) args (rest.mapOps f)
  | .letMany g args rest => .letMany g args (rest.mapOps f)
  | .cond b t e rest => .cond b (t.mapOps f) (e.mapOps f) (rest.mapOps f)
  | .loop body args rest => .loop (fun i => (body i).mapOps f) args (rest.mapOps f)

/-- Wire the inputs to references already available in a larger program. -/
def rewire {I J O : Type} (p : Dataflow Op W I O) (f : I → J) : Dataflow Op W J O :=
  match p with
  | .ret refs => .ret (f ∘ refs)
  | .apply op args rest => .apply op (f ∘ args) (rest.rewire (Sum.map f id))
  | .letMany g args rest => .letMany g (f ∘ args) (rest.rewire (Sum.map f id))
  | .cond b t e rest => .cond (f b) (t.rewire f) (e.rewire f) (rest.rewire (Sum.map f id))
  | .loop body args rest => .loop body (f ∘ args) (rest.rewire (Sum.map f id))

/-- When only the outputs are passed on, the second graph can be wired
    once, at the return of the first. No earlier scope is in reach. -/
def pipe {I J O : Type} (p : Dataflow Op W I J) (q : Dataflow Op W J O) : Dataflow Op W I O :=
  match p with
  | .ret refs => q.rewire refs
  | .apply op args rest => .apply op args (rest.pipe q)
  | .letMany g args rest => .letMany g args (rest.pipe q)
  | .cond b t e rest => .cond b t e (rest.pipe q)
  | .loop body args rest => .loop body args (rest.pipe q)

/-- Connect the outputs of p to q. q can also refer to the original inputs.
    This copies references, even when the same output is used twice. -/
def plug {I J O : Type} (p : Dataflow Op W I J) (q : Dataflow Op W (I ⊕ J) O) : Dataflow Op W I O :=
  match p with
  | .ret refs => q.rewire (Sum.elim id refs)
  | .apply op args rest => .apply op args (rest.plug (q.rewire (Sum.map Sum.inl id)))
  | .letMany g args rest => .letMany g args (rest.plug (q.rewire (Sum.map Sum.inl id)))
  | .cond b t e rest => .cond b t e (rest.plug (q.rewire (Sum.map Sum.inl id)))
  | .loop body args rest => .loop body args (rest.plug (q.rewire (Sum.map Sum.inl id)))

/-- Append one result to a numbered scope. The typed argument vector
    catches arity mistakes and references to future wires at construction. -/
def step {i n : Nat} (op : Op n) (args : Vector (Fin i) n)
    (rest : Dataflow Op W (Fin (i+1)) O) : Dataflow Op W (Fin i) O :=
  .apply op args.get (rest.rewire fun j =>
    if h : j.val < i then .inl ⟨j.val,h⟩ else .inr ())

/-- Continue with the original inputs followed by the child's results. -/
def append {i n : Nat} (p : Dataflow Op W (Fin i) (Fin n))
    (rest : Dataflow Op W (Fin (i+n)) O) : Dataflow Op W (Fin i) O :=
  p.plug (rest.rewire (Fin.addCases Sum.inl Sum.inr))

/-- The body is instantiated at each position when interpreting the graph.
    Its index can distinguish private input requests. -/
def scanIndexed {n : Nat} (body : Fin n → Dataflow Op W (S ⊕ X) (S ⊕ Y)) :
    Dataflow Op W (Batch S n X) (Batch S n Y) :=
  .loop body id (.ret Sum.inr)

def scan (p : Dataflow Op W (S ⊕ X) (S ⊕ Y)) (n : Nat) :
    Dataflow Op W (Batch S n X) (Batch S n Y) :=
  scanIndexed fun _ => p

/-- Each item can have its own requests. There is no carry between items. -/
def mapIndexed {n : Nat} (p : Fin n → Dataflow Op W X Y) :
    Dataflow Op W (Fin n × X) (Fin n × Y) :=
  let body := fun i : Fin n => (show Dataflow Op W (Empty ⊕ X) (Empty ⊕ Y) from
    ((p i).rewire Sum.inr).plug (.ret (Sum.elim Empty.elim Sum.inr)))
  ((scanIndexed body).rewire (Sum.elim Empty.elim id)).plug (.ret (fun iy => .inr (.inr iy)))

def map (p : Dataflow Op W X Y) (n : Nat) : Dataflow Op W (Fin n × X) (Fin n × Y) :=
  mapIndexed fun _ => p

/-- Apply a state transition at each enabled position. A prefix of k
    true bits followed by n-k false bits gives bounded repetition. -/
def repeatWhen {width : Nat} (p : Dataflow Op W (Fin width) (Fin width)) (n : Nat) :
    Dataflow Op W (Fin width ⊕ Fin n) (Fin width) :=
  let body : Dataflow Op W (Fin width ⊕ Unit) (Fin width ⊕ Empty) :=
    .cond (.inr ()) (p.rewire Sum.inl) (.ret Sum.inl)
      (.ret (Sum.elim Sum.inr Empty.elim))
  ((body.scan n).rewire (Sum.map id Prod.fst)).plug (.ret (fun s => .inr (.inl s)))

/-- Operations present in a fragment, independent of the wiring. This
    lets a protocol identify who may have to act before it takes an arm. -/
def operations {I O : Type} (p : Dataflow Op W I O) : List (Σ n, Op n) :=
  match p with
  | .ret _ => []
  | .apply op _ rest => ⟨_,op⟩ :: rest.operations
  | .letMany _ _ rest => rest.operations
  | .cond _ t e rest => t.operations ++ e.operations ++ rest.operations
  | .loop body _ rest =>
    (List.finRange _).flatMap (fun i => (body i).operations) ++ rest.operations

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

/-- `iterateM` over the last t items, each read from the one batch. `iterateM`
    wraps the batch once per item, so its item j is read through j wrappers. -/
def iterateFrom {m : Type → Type w} [Monad m] {V : Type} {n : Nat}
    (f : Fin n → ((S ⊕ X) → V) → m ((S ⊕ Y) → V)) (x : Fin n × X → V) :
    (t : Nat) → t ≤ n → (S → V) → m (Batch S t Y → V)
  | 0, _, s => pure <| Sum.elim s fun z => Fin.elim0 z.1
  | t+1, h, s => do
    let first ← f ⟨n - (t+1),by omega⟩ (Sum.elim s fun a => x (⟨n - (t+1),by omega⟩,a))
    let tail ← iterateFrom f x t (by omega) (fun s => first (.inl s))
    return Sum.elim (fun s => tail (.inl s)) fun (i,y) =>
      match i with
      | ⟨0,_⟩ => first (.inr y)
      | ⟨j+1,h⟩ => tail (.inr (⟨j,Nat.lt_of_succ_lt_succ h⟩,y))

theorem iterateFrom_eq {m : Type → Type w} [Monad m] {V : Type} {n : Nat}
    (f : Fin n → ((S ⊕ X) → V) → m ((S ⊕ Y) → V)) (x : Fin n × X → V) (t : Nat) (h : t ≤ n) (s : S → V) :
    iterateFrom f x t h s = iterateM (fun i : Fin t => f ⟨n - t + i.val,by omega⟩)
      (Sum.elim s fun z => x (⟨n - t + z.1.val,by omega⟩,z.2)) := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih =>
    have at_ : ∀ (i : Fin t) (p : n - t + i.val < n), (⟨n - t + i.val,p⟩ : Fin n) = ⟨n - (t+1) + (i.val+1),by omega⟩ :=
      fun i p => Fin.ext (by show n - t + i.val = n - (t+1) + (i.val+1); omega)
    simp only [iterateFrom,iterateM,ih,at_]
    rfl

def iterateAll {m : Type → Type w} [Monad m] {V : Type} {n : Nat}
    (f : Fin n → ((S ⊕ X) → V) → m ((S ⊕ Y) → V)) (x : Batch S n X → V) : m (Batch S n Y → V) :=
  iterateFrom f (fun z => x (.inr z)) n (Nat.le_refl n) fun s => x (.inl s)

/-- What runs in `iterateM`'s place. -/
@[csimp] theorem iterateM_eq : @iterateM = @iterateAll := by
  funext S X Y m _ V n f x
  unfold iterateAll
  rw [iterateFrom_eq]
  simp only [Nat.sub_self,Nat.zero_add]
  congr 1
  funext z
  cases z <;> rfl

/-- A branch receives suspended computations. Only the interpretation decides
    which operations are performed. Each application binds its result once. -/
def foldM {V : Type} {m : Type → Type w} [Monad m]
    (perform : ∀ {n}, Op n → (Fin n → V) → m V)
    (compute : ∀ {n k}, W n k → (Fin n → V) → m (Thunk (k → V)))
    (choose : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) →
      V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))
    {I O : Type} (p : Dataflow Op W I O) (x : I → V) : m (O → V) :=
  match p with
  | .ret refs => pure (x ∘ refs)
  | .apply op args rest => do
    let value ← perform op (x ∘ args)
    foldM perform compute choose rest (Sum.elim x (fun _ => value))
  | .letMany f args rest => do
    let values ← compute f (x ∘ args)
    foldM perform compute choose rest (Sum.elim x values.get)
  | .cond b t e rest => do
    let value ← choose (fun _ => t.operations ++ e.operations) (x b)
      (fun _ => foldM perform compute choose t x) (fun _ => foldM perform compute choose e x)
    foldM perform compute choose rest (Sum.elim x value)
  | .loop body args rest => do
    let value ← iterateM (fun i => foldM perform compute choose (body i)) (x ∘ args)
    foldM perform compute choose rest (Sum.elim x value)

end Dataflow
end Verity
