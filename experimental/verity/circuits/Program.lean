module

public import verity.Instruction
public import verity.circuits.Description
public import verity.protocols.Message

@[expose] public section

set_option autoImplicit false
namespace Verity
namespace Program

/-- Inputs present before the first round. Registration is provenance,
    with agreement to be checked separately. -/
inductive Initial where
  | constant | registered | prior | privateInput
  deriving DecidableEq, Repr

/-- The full input z is fixed before the interaction. Batch i is delivered
    at P's i-th reached turn, counting from zero. -/
structure Input (n : Nat) where
  initial : Fin n → Initial × Bool
  external : Nat → List Bool := fun _ => []

/-- Batch zero precedes the interaction. Batch i+1 accompanies turn i. -/
abbrev Coins := Nat → List Bool

/-- Additional bits enter one at a time. Graph execution distinguishes
    control signals from the contents of routed messages. -/
inductive Source where
  | external | randomness | control | routed | message (fromParty : String) | challenge
  deriving DecidableEq

inductive Event where
  | deliver (source : Source) (bit : Bool)
  | transmit

/-- Ports are separate from the gate basis. -/
inductive Node (Op : Nat → Type) : Nat → Type where
  | input (source : Source) : Node Op 0
  | gate {a : Nat} (op : Op a) : Node Op a
  | output : Node Op 1

/-- Zero-width bindings log interfaces without allocating wires. -/
inductive Boundary where
  | enter (tag : Option Nat) (path : Option (List Nat))
  | leave

inductive Binding (n : Nat) : Type → Type where
  | record (boundary : Boundary) : Binding n Empty

/-- Bit computations are ordinary programs with explicit input and output operations. -/
abbrev Code (Op : Nat → Type) := Dataflow.Program (Instruction (Node Op) Binding) Empty

end Program

abbrev Program (Op : Nat → Type) (n : Nat) := Program.Code Op (Fin n) (Fin 0)

namespace Program
variable {Op : Nat → Type} {n a : Nat}

def input {O : Type} (s : Source) (k : Code Op (Fin (n+1)) O) : Code Op (Fin n) O :=
  .step (.input s) #v[] k

def output {O : Type} (i : Fin n) (k : Code Op (Fin n) O) : Code Op (Fin n) O :=
  .letOp (.action .output) (fun _ => i) (k.rewire Sum.inl)

def done : Program Op n := .ret Fin.elim0

/-- Lower an annotation to two zero-width bindings. -/
def region {I O : Type} (tag : Option Nat) (ins : List I) (outs : List O)
    (p : Code Op I O) (path : Option (List Nat) := none) : Code Op I O :=
  .letOp (.compute (.record (.enter tag path))) ins.get <|
  .let p Sum.inl <|
  .letOp (.compute (.record .leave)) (Sum.inr ∘ outs.get) <|
  .ret (Sum.inl ∘ Sum.inr)

/-- Count iterations even if an earlier one reached no named calls. -/
def scan {S X Y : Type} (n : Nat) (p : Code Op (S ⊕ X) (S ⊕ Y)) (path : Option (List Nat) := none) :
    Code Op (Dataflow.Batch S n X) (Dataflow.Batch S n Y) :=
  region none [] [] (.scan n (region none [] [] p)) path

/-- Resolve annotation interfaces before inputs or advice. Use the
    static index's paths. Each let reserves one slot for its left child.
    Only the iteration number is supplied at run time. -/
def recordAnnotations {Tag I O : Type} (tag : Tag → Nat)
    (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) (orders : p.Orders := by deriveOrders) :
    Code Op I O := go [] none p orders
where
  go (path : List Nat) (slot : Option Nat) :
    {I O : Type} → (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) →
    p.Orders → Code Op I O
  | _, _, .prim (.action op), _ => .prim (.action (.gate op))
  | _, _, .prim (.compute f), _ => nomatch f
  | _, _, .ret w, _ => .ret w
  | _, _, .let p args rest, d =>
    let i := slot.getD 0
    .let (go (path ++ [i]) none p d.1) args
      (go path (some (i+1)) rest d.2)
  | _, _, .branch b y n, d =>
    let here := path ++ slot.toList
    .branch b (go (here ++ [0]) none y d.2.1)
      (go (here ++ [1]) none n d.2.2)
  | _, _, .scan n body, o =>
    scan n (go [] none body o) (some (path ++ slot.toList))
  | _, _, .annotate t p, d =>
    region (some (tag t)) (List.ofFn d.1.name) (List.ofFn d.2.1.name)
      (go [] (some 0) p d.2.2) (some (path ++ slot.toList))

/-- The actual program path. Each executed primitive adds one gate,
    including gates never used in a message. Keep repeated sends. -/
inductive History (Op : Nat → Type) : Nat → Type where
  | start {n : Nat} (inputs : Fin n → Initial × Bool) : History Op n
  | input {n : Nat} (h : History Op n) (source : Source) (bit : Bool) : History Op (n+1)
  | apply {n a : Nat} (h : History Op n) (op : Op a) (args : Fin a → Fin n) (bit : Bool) :
      History Op (n+1)
  | mark {n : Nat} (h : History Op n) (kind : Boundary) (wires : List Nat) : History Op n
  | test {n : Nat} (h : History Op n) (i : Fin n) : History Op n
  | emit {n : Nat} (h : History Op n) (i : Fin n) : History Op n

/-- Extend a table by one entry. Test the index directly. At runtime
    Fin.lastCases uses reverse induction and visits every intermediate
    entry, which repeats lookups exponentially on nested tables. -/
def snoc {motive : Fin (n+1) → Type} (last : motive (Fin.last n))
    (old : ∀ i : Fin n, motive i.castSucc) (i : Fin (n+1)) : motive i :=
  if h : i.val < n then old ⟨i.val,h⟩
  else (show Fin.last n = i by apply Fin.ext; simp; omega) ▸ last

namespace History

def value : {k : Nat} → History Op k → Bits k
  | _, .start x => fun i => (x i).2
  | _, .mark h _ _ | _, .test h _ => h.value
  | _, .emit h _ => h.value
  | _, .input h _ b | _, .apply h _ _ b => snoc b h.value

def gate : {k : Nat} → History Op k → (i : Fin k) → Gate Op i.val
  | _, .start _ => fun _ => .input
  | _, .mark h _ _ | _, .test h _ => h.gate
  | _, .emit h _ => h.gate
  | _, .input h _ _ => snoc (motive := fun i => Gate Op i.val) .input h.gate
  | _, .apply h op args _ =>
    snoc (motive := fun i => Gate Op i.val) (.apply op args) h.gate

def outputs : {k : Nat} → History Op k → List (Fin k)
  | _, .start _ => []
  | _, .mark h _ _ | _, .test h _ => h.outputs
  | _, .emit h i => h.outputs ++ [i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.outputs.map Fin.castSucc

def sent : {k : Nat} → History Op k → List Bool
  | _, .start _ => []
  | _, .mark h _ _ | _, .test h _ => h.sent
  | _, .emit h i => h.sent ++ [h.value i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.sent

def tests : {k : Nat} → History Op k → List (Fin k)
  | _, .start _ => []
  | _, .input h _ _ | _, .apply h _ _ _ => h.tests.map Fin.castSucc
  | _, .test h i => h.tests ++ [i]
  | _, .mark h _ _ | _, .emit h _ => h.tests

/-- Sibling indices form a path even for nested calls with identical
    gate ranges. Completed calls accumulate in reverse entry order. -/
structure Frame where
  path : List Nat := []
  tag : Option Nat := none
  start : Nat := 0
  inputs : List Nat := []
  next : Nat := 0
  done : List Call := []

abbrev Stack := Frame × List Frame

def Stack.visit (s : Stack) (atGate : Nat) (b : Boundary) (w : List Nat) : Stack :=
  let f := s.1
  match b, s.2 with
  | .enter tag path, parents =>
    ({ path := f.path ++ path.getD [f.next], tag, start := atGate, inputs := w },
      { f with next := f.next + 1 } :: parents)
  | .leave, p :: parents =>
    let children := match f.tag with
      | none => f.done
      | some t => f.done ++ [⟨t, f.path, f.start, atGate, f.inputs, w⟩]
    ({ p with done := children ++ p.done }, parents)
  | .leave, [] => s

def scopes : {k : Nat} → History Op k → Stack
  | _, .start _ => ({},[])
  | k, .mark h b w => h.scopes.visit k b w
  | _, .input h _ _ | _, .apply h _ _ _ | _, .emit h _ | _, .test h _ => h.scopes

def circuit (h : History Op n) : CircuitDescription Op where
  size := n
  gate := h.gate
  outputCount := h.outputs.length
  output := h.outputs.get
  tests := h.tests
  calls := h.scopes.1.done.reverse

def assigned (h : History Op n) : Computation Op := ⟨h.circuit,h.value⟩

abbrev Valid (eval : ∀ {k}, Op k → Bits k → Bool) (h : History Op n) :=
  ∀ i, h.circuit.correctAt eval h.value i

/-- Only arithmetic gates contribute to circuit size. -/
def operations : {k : Nat} → History Op k → Nat
  | _, .start _ => 0
  | _, .mark h _ _ | _, .test h _ | _, .input h _ _ | _, .emit h _ => h.operations
  | _, .apply h _ _ _ => h.operations + 1

/-- One bit per gate, including inputs, in execution order. -/
def trace (h : History Op n) : List Bool := List.ofFn h.value

/-- Unit work per gate, reached conditional and external output. -/
def work (h : History Op n) := h.operations + h.tests.length + h.sent.length

end History

abbrev Snapshot (Op : Nat → Type) := Σ j, History Op j

/-- A suspended graph. The continuation resumes only on the matching
    event. There are no graph instructions in the saved state. -/
inductive State (Op : Nat → Type) where
  | done (now : Snapshot Op)
  | input (now : Snapshot Op) (source : Source) (resume : Bool → State Op)
  | output (now : Snapshot Op) (resume : Unit → State Op)
  | invalid (now : Snapshot Op)

namespace State

def snapshot : State Op → Snapshot Op
  | .done h | .input h .. | .output h _ | .invalid h => h

abbrev size (q : State Op) := q.snapshot.1
abbrev history (q : State Op) := q.snapshot.2

def finished : State Op → Bool
  | .done _ => true
  | _ => false

def advance : State Op → Event → Option (State Op)
  | .input _ s k, .deliver t b => if s = t then some (k b) else none
  | .output _ k, .transmit => some (k ())
  | _, _ => none

def complete (requireHalt : Bool) (q : State Op) : Option (Snapshot Op) :=
  match q with
  | .invalid _ => none
  | _ => if q.finished || !requireHalt then some q.snapshot else none

/-- Closed input consists of external bits only. An output needs no
    response. Reject wrong channels, missing bits and leftover input. -/
def feed : State Op → List Bool → Option (Snapshot Op)
  | .done h, [] => some h
  | .input _ .external k, b :: xs => (k b).feed xs
  | .output _ k, xs => (k ()).feed xs
  | _, _ => none

end State

/-- A fold pauses at a port. Its continuation contains the rest of
    the graph with the wires already bound. -/
def Fold (Op : Nat → Type) (R α : Type) :=
  (α → Snapshot Op → R) → Snapshot Op → R

instance {R : Type} : Monad (Fold Op R) where
  pure x := fun k => k x
  bind p f := fun k => p fun x => f x k

abbrev Build (Op : Nat → Type) := Fold Op (State Op)

def record {R K : Type} {m : Nat} (binding : Binding m K) (w : Fin m → Nat) :
    Fold Op R (Thunk (K → Nat)) :=
  match binding with
  | .record b => fun k h => k (Thunk.mk fun _ => Empty.elim) ⟨_, h.2.mark b (List.ofFn w)⟩

section
variable (eval : ∀ {k}, Op k → Bits k → Bool)

def perform (op : Node Op a) (w : Fin a → Nat) : Build Op Nat :=
  fun k now =>
    let ⟨n,h⟩ := now
    match op with
    | .input s => .input now s (fun b => k n ⟨_, h.input s b⟩)
    | .gate g =>
      if ok : ∀ i, w i < n then
        let src := fun i => (⟨w i,ok i⟩ : Fin n)
        k n ⟨_,h.apply g src (eval g (h.value ∘ src))⟩
      else .invalid now
    | .output =>
      if ok : w 0 < n then .output now fun _ => k (w 0) ⟨_,h.emit ⟨w 0,ok⟩⟩
      else .invalid now

def recordBranch {O : Type} (i : Nat)
    (yes no : Unit → Build Op (O → Nat)) : Build Op (O → Nat) :=
  fun rest now =>
    if ok : i < now.1 then
      let j := (⟨i,ok⟩ : Fin now.1)
      let next := if now.2.value j then yes () else no ()
      next rest ⟨_,now.2.test j⟩
    else .invalid now

def start (p : Program Op n) (x : Fin n → Initial × Bool) : State Op :=
  p.foldActions (perform eval) record (fun _ => recordBranch) Fin.val
    (fun _ => .done) ⟨_,.start x⟩

def run (q : State Op) (es : List Event) := es.foldlM State.advance q

def execute (requireHalt : Bool) (p : Program Op n) (x : Fin n → Initial × Bool)
    (es : List Event) := (run (start eval p x) es).bind (State.complete requireHalt)

end

inductive BitOp : Nat → Type where
  | nand : BitOp 2

def BitOp.eval : ∀ {k}, BitOp k → Bits k → Bool
  | _, .nand, v => !(v 0 && v 1)

def closed (f : Program BitOp 2) (x : List Bool) :=
  (start BitOp.eval f fun i => (.constant, i == 1)).feed x

end Program
end Verity
