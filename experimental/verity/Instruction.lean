module

public import verity.Program

/-! Programs with numbered operands. The caller chooses the operations
    and the functions used for pure bindings. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
universe u v w

/-- The vocabulary used by programs and protocols with numbered inputs.
    Only actions can perform effects. Local functions may return many wires. -/
inductive Instruction (A : Nat → Type u) (W : Nat → Type → Type) :
    Type → Type → Type (max 1 u) where
  | action {n} (op : A n) : Instruction A W (Fin n) Unit
  | compute {n K} (f : W n K) : Instruction A W (Fin n) K

/-- For circuits every computation must be an explicit gate. -/
abbrev GatesOnly (_ : Nat) (_ : Type) := Empty

namespace Dataflow.Program
variable {I J O : Type} {n : Nat}
variable {A : Nat → Type u} {W : Nat → Type → Type}
local notation "D" => Program (Instruction A W) Empty

/-- Append one action to a numbered scope. -/
def step {i n : Nat} (op : A n) (args : Vector (Fin i) n)
    (rest : D (Fin (i+1)) O) : D (Fin i) O :=
  .letOp (.action op) args.get (rest.rewire fun j =>
    if h : j.val < i then .inl ⟨j.val,h⟩ else .inr ())

def append {i n : Nat} (p : D (Fin i) (Fin n))
    (rest : D (Fin (i+n)) O) : D (Fin i) O :=
  (rest.rewire (Fin.addCases Sum.inl Sum.inr)).comp p.withInput

/-- Implement the actions, retaining all local computations. -/
def implement {B : Nat → Type v} (rule : ∀ {n}, A n → Program (Instruction B W) Empty (Fin n) Unit) :
    ∀ {X Y}, Instruction A W X Y → Program (Instruction B W) Empty X Y
  | _, _, .action op => rule op
  | _, _, .compute f => .prim (.compute f)

def mapActions {B : Nat → Type v} (p : D I O) (f : ∀ {n}, A n → B n) :
    Program (Instruction B W) Empty I O :=
  p.expand (implement fun a => .prim (.action (f a)))

def action? : Operation (Instruction A W) → Option (Σ n, A n)
  | ⟨_, _, .action (n := n) op⟩ => some ⟨n, op⟩
  | ⟨_, _, .compute _⟩ => none

def actions (p : D I O) := p.operations.filterMap action?

variable {V : Type} {m : Type → Type w} [Monad m]
  (perform : ∀ {n}, A n → (Fin n → V) → m V)
  (compute : ∀ {n K}, W n K → (Fin n → V) → m (Thunk (K → V)))
  (select : ∀ {k : Type}, (Unit → List (Σ n, A n)) → V →
    (Unit → m (k → V)) → (Unit → m (k → V)) → m (k → V))

def dispatch : ∀ {X Y}, Instruction A W X Y → (X → V) → m (Y → V)
  | _, _, .action op, x => do
    let v ← perform op x
    pure fun _ => v
  | _, _, .compute f, x => do
    let y ← compute f x
    pure y.get

-- Specializing this interpreter to Id can defer an action until its result
-- wire is read, repeating it for every use. Keep the monadic bind here.
@[nospecialize] def foldActions (p : D I O) (x : I → V) : m (O → V) :=
  p.runWith (dispatch perform compute)
    (fun ops => select (fun _ => (ops ()).filterMap action?)) x

end Dataflow.Program
end Verity
