module

public import verity.Wires

/-! Programs retain call boundaries and uniform scans for structural queries.
    Inputs and outputs name wires. Their values are assigned by the evaluator. -/

@[expose] public section
set_option autoImplicit false
namespace Verity
universe u v w

namespace Dataflow

/-- A local operation on wires carrying values of type V. -/
abbrev LocalFn (V A B : Type) := (A → V) → B → V

inductive Program (G : Type → Type → Type u) (Tag : Type v) : Type → Type → Type (max 1 u v) where
  | prim {I O} (gate : G I O) : Program G Tag I O
  | ret {I O} (out : O → I) : Program G Tag I O
  | let {I O A B} (p : Program G Tag A B) (args : A → I)
      (rest : Program G Tag (I ⊕ B) O) : Program G Tag I O
  | branch {I O} (test : I) (yes no : Program G Tag I O) : Program G Tag I O
  | scan {S X Y} (n : Nat) (step : Program G Tag (S ⊕ X) (S ⊕ Y)) :
      Program G Tag (Batch S n X) (Batch S n Y)
  | annotate {I O} (tag : Tag) (body : Program G Tag I O) : Program G Tag I O

namespace Program
variable {G : Type → Type → Type u} {Tag : Type v} {I J O S X Y : Type} {n : Nat}

/-- Run p, then q. Composition introduces no name. -/
def seq (p : Program G Tag I J) (q : Program G Tag J O) : Program G Tag I O :=
  .let p id (.let q Sum.inr (.ret Sum.inr))

scoped infixr:80 " ≫ " => Program.seq

/-- Build an explicit sequence when the step varies by index. Use scan for a uniform body. -/
def scanIndexed (body : Fin n → Program G Tag (S ⊕ X) (S ⊕ Y)) :
    Program G Tag (Batch S n X) (Batch S n Y) :=
  go n 0 (by simp)
where
  go : (k offset : Nat) → offset + k ≤ n → Program G Tag (Batch S k X) (Batch S k Y)
  | 0, _, _ => .ret (Sum.elim Sum.inl fun z => Fin.elim0 z.1)
  | k+1, offset, h =>
    .let (body ⟨offset, by omega⟩) (Sum.map id (fun x => (0,x))) <|
    .let (go k (offset+1) (by omega))
      (Sum.elim (fun s => .inr (.inl s)) fun (i,x) => .inl (.inr (i.succ,x))) <|
    .ret (Sum.elim (fun s => .inr (.inl s)) fun (i,y) =>
      Fin.cases (.inl (.inr (.inr y))) (fun j => .inr (.inr (j,y))) i)

def rewire (p : Program G Tag I O) (refs : I → J) : Program G Tag J O :=
  .let p refs (.ret Sum.inr)

def withInput (p : Program G Tag I O) : Program G Tag I (I ⊕ O) :=
  .let p id (.ret id)

/-- Replace each gate by a program with the same interface. Keep the
    original control flow, wiring and annotations, including unused arguments. -/
def expand {Other : Type → Type → Type w}
    (rule : ∀ {A B}, G A B → Program Other Tag A B) :
    {I O : Type} → Program G Tag I O → Program Other Tag I O
  | _, _, .prim g => rule g
  | _, _, .ret r => .ret r
  | _, _, .let p args rest => .let (p.expand rule) args (rest.expand rule)
  | _, _, .branch b y n => .branch b (y.expand rule) (n.expand rule)
  | _, _, .scan n step => .scan n (step.expand rule)
  | _, _, .annotate t p => .annotate t (p.expand rule)

/-- A scan that keeps only the final state. -/
def fold (n : Nat) (p : Program G Tag (S ⊕ X) S) : Program G Tag (Batch S n X) S :=
  let step : Program G Tag (S ⊕ X) (S ⊕ Empty) := seq p (.ret (Sum.elim id Empty.elim))
  seq (.scan n step) (.ret Sum.inl)

/-- Evidence for consumers that enumerate call interfaces and branch joins.
    Neither an annotation nor a wire reference itself requires a numbering. -/
def Orders : {I O : Type} → Program G Tag I O → Type
  | _, _, .prim _ | _, _, .ret _ => Unit
  | _, _, .let p _ rest => Orders p × Orders rest
  | _, O, .branch _ yes no => Numbering O × Orders yes × Orders no
  | _, _, .scan _ step => Orders step
  | I, O, .annotate _ body => Numbering I × Numbering O × Orders body

/-- Keep, translate, or remove annotations without changing any wires. -/
def filterMapAnnotations {T : Type v} (f : Tag → Option T) :
    {I O : Type} → Program G Tag I O → Program G T I O
  | _, _, .prim g => .prim g
  | _, _, .ret out => .ret out
  | _, _, .let p args rest => .let (p.filterMapAnnotations f) args (rest.filterMapAnnotations f)
  | _, _, .branch b yes no => .branch b (yes.filterMapAnnotations f) (no.filterMapAnnotations f)
  | _, _, .scan k body => .scan k (body.filterMapAnnotations f)
  | _, _, .annotate tag body =>
    let p := body.filterMapAnnotations f
    match f tag with
    | none => p
    | some a => .annotate a p

/-- Removing an annotation drops just its two interface numberings. -/
def Orders.filterMap {T : Type v} (f : Tag → Option T) :
    {I O : Type} → (p : Program G Tag I O) → Orders p → Orders (p.filterMapAnnotations f)
  | _, _, .prim _, _ | _, _, .ret _, _ => ()
  | _, _, .let p _ q, d => (filterMap f p d.1, filterMap f q d.2)
  | _, _, .branch _ p q, d => (d.1,filterMap f p d.2.1, filterMap f q d.2.2)
  | _, _, .scan _ p, d => filterMap f p d
  | _, _, .annotate t p, d => by
    rw [filterMapAnnotations]
    cases f t with
    | none => exact filterMap f p d.2.2
    | some _ => exact (d.1,d.2.1,filterMap f p d.2.2)

def letOp {A B : Type} (op : G A B) (args : A → I)
    (rest : Program G Tag (I ⊕ B) O) : Program G Tag I O :=
  .let (.prim op) args rest

def cond {K : Type} (test : I) (yes no : Program G Tag I K)
    (rest : Program G Tag (I ⊕ K) O) : Program G Tag I O :=
  .let (.branch test yes no) id rest

def comp (g : Program G Tag J O) (f : Program G Tag I J) : Program G Tag I O :=
  f ≫ g

/-- Each item receives its own inputs. -/
def mapIndexed {n : Nat} (p : Fin n → Program G Tag X Y) :
    Program G Tag (Fin n × X) (Fin n × Y) :=
  let body := fun i : Fin n => (show Program G Tag (Empty ⊕ X) (Empty ⊕ Y) from
    (ret (Sum.elim Empty.elim id)).comp ((p i).rewire Sum.inr))
  (ret Sum.inr).comp ((scanIndexed body).rewire (Sum.elim Empty.elim id))

def map (p : Program G Tag X Y) (n : Nat) : Program G Tag (Fin n × X) (Fin n × Y) :=
  let body : Program G Tag (Empty ⊕ X) (Empty ⊕ Y) :=
    p.rewire Sum.inr ≫ .ret (Sum.elim Empty.elim id)
  (scan n body).rewire (Sum.elim Empty.elim id) ≫ .ret Sum.inr

/-- Apply a state transition at each enabled position. A prefix of k
    true bits followed by n-k false bits gives bounded repetition. -/
def repeatWhen {width : Nat} (p : Program G Tag (Fin width) (Fin width)) (n : Nat) :
    Program G Tag (Fin width ⊕ Fin n) (Fin width) :=
  let body : Program G Tag (Fin width ⊕ Unit) (Fin width ⊕ Empty) :=
    .cond (.inr ()) (p.rewire Sum.inl) (.ret Sum.inl)
      (.ret (Sum.elim Sum.inr Empty.elim))
  (ret Sum.inl).comp ((scan n body).rewire (Sum.map id Prod.fst))

/-- Static occurrences, including both arms of a branch. -/
def count [BEq Tag] (tag : Tag) : {I O : Type} → Program G Tag I O → Nat
  | _, _, .prim _ | _, _, .ret _ => 0
  | _, _, .let p _ rest => p.count tag + rest.count tag
  | _, _, .branch _ yes no => yes.count tag + no.count tag
  | _, _, .scan k body => k * body.count tag
  | _, _, .annotate t body => (if t == tag then 1 else 0) + body.count tag

/-- Closed programs assembled from standard bundles supply these automatically. -/
macro "deriveOrders" : tactic =>
  `(tactic| repeat' first | exact () | refine Prod.mk ?_ ?_ | infer_instance)

abbrev Operation (G : Type → Type → Type u) := Σ A, Σ B, G A B

/-- Static order, including both arms. The branch handler can inspect
    this inventory lazily when the audience depends on the arms. -/
def operations : {I O : Type} → Program G Tag I O → List (Operation G)
  | _, _, .ret _ => []
  | _, _, .prim g => [⟨_, _, g⟩]
  | _, _, .let p _ t | _, _, .branch _ p t => p.operations ++ t.operations
  | _, _, .scan n step => (List.finRange n).flatMap fun _ => step.operations
  | _, _, .annotate _ p => p.operations

/-- Interpret control flow with an effectful branch handler. The two
    continuations are suspended until the handler chooses an arm. -/
@[nospecialize] def runWith {m : Type → Type w} [Monad m] {V : Type}
    (eval : ∀ {A B}, G A B → (A → V) → m (B → V))
    (choose : ∀ {O : Type}, (Unit → List (Operation G)) → V → (Unit → m (O → V)) → (Unit → m (O → V)) → m (O → V)) :
    {I O : Type} → Program G Tag I O → (I → V) → m (O → V)
  | _, _, .prim g, x => eval g x
  | _, _, .ret out, x => pure (x ∘ out)
  | _, _, .let p args rest, x => do
    let y ← runWith eval choose p (x ∘ args)
    runWith eval choose rest (Sum.elim x y)
  | _, _, .branch b yes no, x =>
    choose (fun _ => yes.operations ++ no.operations) (x b) (fun _ => runWith eval choose yes x) (fun _ => runWith eval choose no x)
  | _, _, .scan n step, x => iterateM (n := n) (fun _ => runWith eval choose step) x
  | _, _, .annotate _ body, x => runWith eval choose body x

/-- Ordinary evaluation follows only the chosen arm. -/
def run {m : Type → Type w} [Monad m] {V : Type}
    (eval : ∀ {A B}, G A B → (A → V) → m (B → V)) (test : V → Bool)
    (p : Program G Tag I O) (x : I → V) : m (O → V) :=
  p.runWith eval (fun _ b yes no => if test b then yes () else no ()) x

end Program
end Dataflow
end Verity
