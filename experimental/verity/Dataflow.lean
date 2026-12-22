set_option autoImplicit false
namespace Verity
universe u

/-- Every reference is in scope. A conditional binds the outputs of
    its selected branch once before continuing with a shared suffix. -/
inductive Dataflow (Op : Nat → Type u) : Type → Type → Type (max 1 u) where
  | ret {I O} (refs : O → I) : Dataflow Op I O
  | apply {I O n} (op : Op n) (args : Fin n → I)
      (rest : Dataflow Op (I ⊕ Unit) O) : Dataflow Op I O
  | cond {I O} {k : Nat} (test : I) (yes no : Dataflow Op I (Fin k))
      (rest : Dataflow Op (I ⊕ Fin k) O) : Dataflow Op I O

namespace Dataflow
variable {Op : Nat → Type u} {I J O S X Y : Type}

/-- Wire the inputs to references already available in a larger program. -/
def rewire {I J O : Type} (p : Dataflow Op I O) (f : I → J) : Dataflow Op J O :=
  match p with
  | .ret refs => .ret (f ∘ refs)
  | .apply op args rest => .apply op (f ∘ args) (rest.rewire (Sum.map f id))
  | .cond b t e rest => .cond (f b) (t.rewire f) (e.rewire f) (rest.rewire (Sum.map f id))

/-- Connect the outputs of p to q. q can also refer to the original inputs.
    This copies references, even when the same output is used twice. -/
def plug {I J O : Type} (p : Dataflow Op I J) (q : Dataflow Op (I ⊕ J) O) : Dataflow Op I O :=
  match p with
  | .ret refs => q.rewire (Sum.elim id refs)
  | .apply op args rest => .apply op args (rest.plug (q.rewire (Sum.map Sum.inl id)))
  | .cond b t e rest => .cond b t e (rest.plug (q.rewire (Sum.map Sum.inl id)))

/-- Append one result to a numbered scope. The typed argument vector
    catches arity mistakes and references to future wires at construction. -/
def step {i n : Nat} (op : Op n) (args : Vector (Fin i) n)
    (rest : Dataflow Op (Fin (i+1)) O) : Dataflow Op (Fin i) O :=
  .apply op args.get (rest.rewire fun j =>
    if h : j.val < i then .inl ⟨j.val,h⟩ else .inr ())

/-- Continue with the original inputs followed by the child's results. -/
def append {i n : Nat} (p : Dataflow Op (Fin i) (Fin n))
    (rest : Dataflow Op (Fin (i+n)) O) : Dataflow Op (Fin i) O :=
  p.plug (rest.rewire (Fin.addCases Sum.inl Sum.inr))

abbrev Batch (S : Type) (n : Nat) (X : Type) := S ⊕ (Fin n × X)

/-- Unroll copies of an arbitrary body. Each copy reads its own item
    and the preceding carry. Preserve all item outputs and the final carry. -/
def scan (p : Dataflow Op (S ⊕ X) (S ⊕ Y)) :
    (n : Nat) → Dataflow Op (Batch S n X) (Batch S n Y)
  | 0 => .ret (Sum.elim Sum.inl fun z => Fin.elim0 z.1)
  | n+1 =>
    let first : Dataflow Op (Batch S (n+1) X) (S ⊕ Y) :=
      p.rewire (Sum.map id (fun x => (0,x)))
    let tail := (scan p n).rewire (J := Batch S (n+1) X ⊕ (S ⊕ Y))
      (Sum.elim (fun s => .inr (.inl s)) (fun (i,x) => .inl (.inr (i.succ,x))))
    first.plug (tail.plug (.ret (Sum.elim (fun s => .inr (.inl s)) fun (i,y) =>
      Fin.cases (.inl (.inr (.inr y))) (fun j => .inr (.inr (j,y))) i)))

/-- The carry is zero wires. No ordering message is inserted. -/
def map (p : Dataflow Op X Y) (n : Nat) : Dataflow Op (Fin n × X) (Fin n × Y) :=
  let body : Dataflow Op (Empty ⊕ X) (Empty ⊕ Y) :=
    (p.rewire Sum.inr).plug (.ret (Sum.elim Empty.elim Sum.inr))
  ((body.scan n).rewire (Sum.elim Empty.elim id)).plug (.ret (fun iy => .inr (.inr iy)))

/-- Apply a state transition at each enabled position. A prefix of k
    true bits followed by n-k false bits gives bounded repetition. -/
def repeatWhen {width : Nat} (p : Dataflow Op (Fin width) (Fin width)) (n : Nat) :
    Dataflow Op (Fin width ⊕ Fin n) (Fin width) :=
  let body : Dataflow Op (Fin width ⊕ Unit) (Fin width ⊕ Empty) :=
    .cond (.inr ()) (p.rewire Sum.inl) (.ret Sum.inl)
      (.ret (Sum.elim Sum.inr Empty.elim))
  ((body.scan n).rewire (Sum.map id Prod.fst)).plug (.ret (fun s => .inr (.inl s)))

/-- Operations present in a fragment, independent of the wiring. This
    lets a protocol identify who may have to act before it takes an arm. -/
def operations {I O : Type} (p : Dataflow Op I O) : List (Σ n, Op n) :=
  match p with
  | .ret _ => []
  | .apply op _ rest => ⟨_,op⟩ :: rest.operations
  | .cond _ t e rest => t.operations ++ e.operations ++ rest.operations

/-- A branch receives suspended computations. Only the interpretation decides
    which operations are performed. Each application binds its result once. -/
def foldM {V : Type} {m : Type → Type} [Monad m]
    (perform : ∀ {n}, Op n → (Fin n → V) → m V)
    (choose : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) →
      V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))
    {I O : Type} (p : Dataflow Op I O) (x : I → V) : m (O → V) :=
  match p with
  | .ret refs => pure (x ∘ refs)
  | .apply op args rest => do
    let value ← perform op (x ∘ args)
    foldM perform choose rest (Sum.elim x (fun _ => value))
  | .cond b t e rest => do
    let value ← choose (fun _ => t.operations ++ e.operations) (x b)
      (fun _ => foldM perform choose t x) (fun _ => foldM perform choose e x)
    foldM perform choose rest (Sum.elim x value)

end Dataflow
end Verity
