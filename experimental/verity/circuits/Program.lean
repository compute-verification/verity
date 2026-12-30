module

public import verity.Dataflow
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

end Program

/-- A finite dataflow graph with n initial wires. Outputs are explicit
    because a prover may transmit before receiving the next input. -/
abbrev Program (Op : Nat → Type) (n : Nat) :=
  Dataflow (Instruction (Program.Node Op) GatesOnly) (Fin n) (Fin 0)

namespace Program
variable {Op : Nat → Type} {n a : Nat}

/-- A port reads one new bit or transmits an existing wire. -/
def input {O : Type} (s : Source)
    (k : Dataflow (Instruction (Node Op) GatesOnly) (Fin (n+1)) O) :
    Dataflow (Instruction (Node Op) GatesOnly) (Fin n) O :=
  .step (.input s) #v[] k

def output {O : Type} (i : Fin n)
    (k : Dataflow (Instruction (Node Op) GatesOnly) (Fin n) O) :
    Dataflow (Instruction (Node Op) GatesOnly) (Fin n) O :=
  .letOp (.action .output) (fun _ => i) (k.rewire Sum.inl)

def done : Program Op n := .ret Fin.elim0

/-- A conditional with no common suffix. -/
def branch (test : Fin n) (yes no : Program Op n) : Program Op n :=
  .cond test yes no (.ret Sum.inr)

/-- The actual program path. Each executed primitive adds one gate,
    including gates never used in a message. Keep repeated sends. -/
inductive History (Op : Nat → Type) : Nat → Type where
  | start {n : Nat} (inputs : Fin n → Initial × Bool) : History Op n
  | input {n : Nat} (h : History Op n) (source : Source) (bit : Bool) : History Op (n+1)
  | apply {n a : Nat} (h : History Op n) (op : Op a) (args : Fin a → Fin n) (bit : Bool) :
      History Op (n+1)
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
  | _, .test h _ => h.value
  | _, .emit h _ => h.value
  | _, .input h _ b | _, .apply h _ _ b => snoc b h.value

def gate : {k : Nat} → History Op k → (i : Fin k) → Gate Op i.val
  | _, .start _ => fun _ => .input
  | _, .test h _ => h.gate
  | _, .emit h _ => h.gate
  | _, .input h _ _ => snoc (motive := fun i => Gate Op i.val) .input h.gate
  | _, .apply h op args _ =>
    snoc (motive := fun i => Gate Op i.val) (.apply op args) h.gate

def outputs : {k : Nat} → History Op k → List (Fin k)
  | _, .start _ => []
  | _, .test h _ => h.outputs
  | _, .emit h i => h.outputs ++ [i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.outputs.map Fin.castSucc

def sent : {k : Nat} → History Op k → List Bool
  | _, .start _ => []
  | _, .test h _ => h.sent
  | _, .emit h i => h.sent ++ [h.value i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.sent

def circuit (h : History Op n) : CircuitDescription Op where
  size := n
  gate := h.gate
  outputCount := h.outputs.length
  output := h.outputs.get

/-- Only arithmetic gates contribute to circuit size. -/
def operations : {k : Nat} → History Op k → Nat
  | _, .start _ => 0
  | _, .test h _ | _, .input h _ _ | _, .emit h _ => h.operations
  | _, .apply h _ _ _ => h.operations + 1

/-- One bit per gate, including inputs, in execution order. -/
def trace (h : History Op n) : List Bool := List.ofFn h.value

def choices : {k : Nat} → History Op k → List (Fin k)
  | _, .start _ => []
  | _, .input h _ _ | _, .apply h _ _ _ => h.choices.map Fin.castSucc
  | _, .test h i => h.choices ++ [i]
  | _, .emit h _ => h.choices

/-- Unit work per gate, reached conditional and external output. -/
def work (h : History Op n) := h.operations + h.choices.length + h.sent.length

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
def Build (Op : Nat → Type) (α : Type) :=
  (α → Snapshot Op → State Op) → Snapshot Op → State Op

instance instMonadBuild : Monad (Build Op) where
  pure x := fun k => k x
  bind p f := fun k => p fun x => f x k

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

def choose {k : Nat} (_ : Unit → List (Σ n, Node Op n)) (i : Nat)
    (yes no : Unit → Build Op (Fin k → Nat)) : Build Op (Fin k → Nat) :=
  fun rest now =>
    if ok : i < now.1 then
      let j := (⟨i,ok⟩ : Fin now.1)
      let next := if now.2.value j then yes () else no ()
      next rest ⟨_,now.2.test j⟩
    else .invalid now

def start (p : Program Op n) (x : Fin n → Initial × Bool) : State Op :=
  p.foldActions (m := Build Op) (perform eval) (fun h => h.elim) choose Fin.val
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
