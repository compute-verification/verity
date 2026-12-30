module

public import verity.protocols.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {Op : Nat → Type u} {I : Inputs} {X Y : Type} {m : Type → Type} [Monad m]

/-- The provider is invoked once per reached request. It can sample fresh
    randomness or read a clock. An unavailable input aborts this branch. -/
abbrev Provider (I : Inputs) (m : Type → Type) := ∀ {p α}, I p α → m (Option α)

/-- An endpoint can supply only its own private inputs. -/
abbrev LocalProvider (I : Inputs) (p : Party) (m : Type → Type) :=
  ∀ {α}, I p α → m (Option α)

def PrivateInput.respond {p : Party} {α : Type} (input : PrivateInput I p α)
    (provide : LocalProvider I p m) (f : α → List Message → Option Message)
    (xs : List Message) : m (Option Message) :=
  match input, f with
  | .none, f => pure <| f () xs
  | .ask request, f => do return (← provide request).bind (fun x => f x xs)
  | .whenActive request active, f => do
    if active xs then return (← provide request).bind (fun x => f (some x) xs)
    else return f Option.none xs

def Local.respond {n : Nat} (a : Local I n) (provide : LocalProvider I a.party m)
    (xs : List Message) : m (Option Message) :=
  a.input.respond provide a.apply xs

/-- A selector is a one-bit message. A malformed or unavailable one
    disables both arms. Its descendants receive missing results. -/
def selectorBit : Option Message → Option Bool
  | some [b] => some b
  | _ => none

/-- The reference interpreter records which actions may depend on a choice. -/
def participants (action : ∀ {n}, Op n → Local I n) (ops : List (Σ n, Op n)) : List Party :=
  (ops.map fun op => (action op.2).party).eraseDups

/-- A party in either arm needs to know whether it acts. The caller
    delivers just the decision to these parties, including on failure.
    No one is added merely for appearing before or after the choice. -/
def branch (action : ∀ {n}, Op n → Local I n)
    (deliver : List Party → Option Bool → m Unit) {k : Type}
    (arms : Unit → List (Σ n, Op n)) (test : Option Message)
    (yes no : Unit → m (k → Option Message)) : m (k → Option Message) := do
  let b := selectorBit test
  deliver (participants action (arms ())) b
  match b with
  | some true => yes ()
  | some false => no ()
  | none => return fun _ => none

/-- Materialize the result before any consumer runs. A missing input
    suppresses all outputs just as it suppresses a single round. -/
def localResults {n : Nat} {k : Type} (f : WireFn n k) (args : Fin n → Option Message) :
    m (Thunk (k → Option Message)) := do
  let some xs := (Vector.ofFn args).mapM id | return .pure fun _ => none
  let values := f xs.get
  return .pure (some ∘ values.get)

/-- The graph owns the wiring. The handler gets just this action and its
    ordered arguments. A missing dependency suppresses the request. -/
def interactFlow {W : Nat → Type → Type} (p : Dataflow.Program (Instruction Op W) Empty X Y) (action : ∀ {n}, Op n → Local I n)
    (reply : ∀ {n}, Local I n → Option (List Message) → m (Option Message))
    (deliver : List Party → Option Bool → m Unit) (x : X → Option Message)
    (localOp : ∀ {n k}, W n k → WireFn n k := by exact fun f => f) : m (Y → Option Message) :=
  p.foldActions (fun op args => reply (action op) ((List.ofFn args).mapM id))
    (fun f => localResults (localOp f)) (branch action deliver) x

def runFlow {W : Nat → Type → Type} (p : Dataflow.Program (Instruction Op W) Empty X Y)
    (provide : Provider I m) (deliver : List Party → Option Bool → m Unit)
    (x : X → Option Message)
    (action : ∀ {n}, Op n → Local I n := by exact fun op => op)
    (localOp : ∀ {n k}, W n k → WireFn n k := by exact fun f => f) : m (Y → Option Message) :=
  interactFlow p action (fun a xs => match xs with
    | none => pure none
    | some values => a.respond provide values) deliver x localOp

/-- One event of the logical message interpreter. A turn with a missing
    argument is skipped as a whole. A direct wire execution instead
    records each completed transfer in `Endpoint.history`. -/
inductive Delivery where
  | turn (index : Nat) (party : Party) (args : Option (List Message)) (reply : Option Message)
  | choice (recipients : List Party) (selected : Option Bool)
  deriving DecidableEq

abbrev Log := List Delivery

inductive LocalEvent where
  | action (args : List Message) (reply : Option Message)
  | skip
  | choice (selected : Option Bool)
  deriving DecidableEq

/-- Restrict one logical event to its recipient. No global index, audience
    or marker for another party's activity enters the local history. -/
@[simp] def Delivery.atParty (p : Party) : Delivery → Option LocalEvent
  | .turn _ q args y =>
    if q == p then some (match args with
      | none => .skip
      | some xs => .action xs y)
    else none
  | .choice ps b => if ps.contains p then some (.choice b) else none

abbrev View := List LocalEvent

/-- The local events in execution order. The caller supplies the party's
    initial inputs and coins separately. -/
@[simp] def Execution.view (p : Party) (h : Log) : View :=
  h.filterMap (Delivery.atParty p)

end Rounds
