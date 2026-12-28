import verity.circuits.Description
import verity.protocols.Message

/- Finite, interactive prover programs. n is the number of gates already
   available. A branch chooses code using an existing bit. The program
   has no access to a future delivery, the verifier tape or the schedule. -/
set_option autoImplicit false
namespace Verity

abbrev CircuitDescription.InputGate {Op : Nat → Type} (D : CircuitDescription Op) :=
  {g : D.Gate // D.computed g = false}

/-- The actual circuit C. Assign bits only to input gates, including
    deliveries during the interaction. All other values follow by evaluation. -/
structure Computation (Op : Nat → Type) where
  circuit : CircuitDescription Op
  input : circuit.InputGate → Bool

def Computation.trace {Op : Nat → Type} (C : Computation Op)
    (eval : ∀ {k}, Op k → Bits k → Bool) : C.circuit.Trace :=
  C.circuit.evaluate eval fun g =>
    if h : C.circuit.computed g = false then C.input ⟨g,h⟩ else false

namespace Program

/-- Inputs present before the first round. Registration is provenance,
    with agreement to be checked separately. -/
inductive Initial where
  | constant | registered | prior | privateInput
  deriving DecidableEq, Repr

/-- The full input x is fixed before the interaction. Batch i is delivered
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

end Program

inductive Program (Op : Nat → Type) : Nat → Type where
  | halt {n} : Program Op n
  | receive {n} (source : Program.Source) (next : Program Op (n+1)) : Program Op n
  | compute {n a} (op : Op a) (args : Fin a → Fin n) (next : Program Op (n+1)) : Program Op n
  | send {n} (i : Fin n) (next : Program Op n) : Program Op n
  | branch {n} (i : Fin n) (yes no : Program Op n) : Program Op n

namespace Program
variable {Op : Nat → Type} {n a : Nat}

/-- The actual program path. Each executed primitive adds one gate,
    including gates never used in a message. Keep repeated sends. -/
inductive History (Op : Nat → Type) : Nat → Type where
  | start {n : Nat} (inputs : Fin n → Initial × Bool) : History Op n
  | input {n : Nat} (h : History Op n) (source : Source) (bit : Bool) : History Op (n+1)
  | apply {n a : Nat} (h : History Op n) (op : Op a) (args : Fin a → Fin n) (bit : Bool) :
      History Op (n+1)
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
  | _, .emit h _ => h.value
  | _, .input h _ b | _, .apply h _ _ b => snoc b h.value

def gate : {k : Nat} → History Op k → (i : Fin k) → Gate Op i.val
  | _, .start _ => fun _ => .input
  | _, .emit h _ => h.gate
  | _, .input h _ _ => snoc (motive := fun i => Gate Op i.val) .input h.gate
  | _, .apply h op args _ =>
    snoc (motive := fun i => Gate Op i.val) (.apply op args) h.gate

def outputs : {k : Nat} → History Op k → List (Fin k)
  | _, .start _ => []
  | _, .emit h i => h.outputs ++ [i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.outputs.map Fin.castSucc

def sent : {k : Nat} → History Op k → List Bool
  | _, .start _ => []
  | _, .emit h i => h.sent ++ [h.value i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.sent

def circuit (h : History Op n) : CircuitDescription Op where
  size := n
  gate := h.gate
  outputCount := h.outputs.length
  output := h.outputs.get

/-- Count each applied gate once. An emit records an output reference.
    Boolean.unroll also applies a copy gate per branch and output. -/
def operations : {k : Nat} → History Op k → Nat
  | _, .start _ => 0
  | _, .input h _ _ | _, .emit h _ => h.operations
  | _, .apply h _ _ _ => h.operations + 1

/-- One bit per gate, including inputs, in execution order. -/
def trace (h : History Op n) : List Bool := List.ofFn h.value

def assigned (h : History Op n) : Computation Op :=
  ⟨h.circuit,fun i => h.value i.val⟩

def Valid (eval : ∀ {k}, Op k → Bits k → Bool) (h : History Op n) :=
  ∀ i, h.circuit.correctAt eval h.value i

end History

/-- Execute P up to the next interaction after the supplied events.
    At a period boundary P can still be waiting to send or receive.
    For a complete conversation require it to halt. No send event supplies
    the expected answer, and a channel mismatch always fails. -/
def execute (eval : ∀ {k}, Op k → Bits k → Bool) (requireHalt : Bool) :
    {k : Nat} → Program Op k → History Op k → List Event → Option (Σ j, History Op j)
  | _, .halt, h, [] => some ⟨_,h⟩
  | _, .compute op args next, h, es =>
    execute eval requireHalt next (h.apply op args (eval op (h.value ∘ args))) es
  | _, .branch i yes no, h, es =>
    if h.value i then execute eval requireHalt yes h es else execute eval requireHalt no h es
  | _, .receive s next, h, .deliver t b :: es =>
    if s = t then execute eval requireHalt next (h.input t b) es else none
  | _, .send i next, h, .transmit :: es => execute eval requireHalt next (h.emit i) es
  | _, .receive _ _, h, [] | _, .send _ _, h, [] =>
    if requireHalt then none else some ⟨_,h⟩
  | _, _, _, _ => none

end Program
end Verity
