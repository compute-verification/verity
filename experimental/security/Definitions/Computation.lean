module

public import verity.circuits.ProgramCode

@[expose] public section

set_option autoImplicit false
namespace Verity

abbrev CircuitDescription.InputGate {Op : Nat → Type} (D : CircuitDescription Op) :=
  {g : D.Gate // D.computed g = false}

/-- The actual circuit C. Assign bits only to input gates, including
    deliveries during the interaction. All other values follow by evaluation. -/
structure Computation (Op : Nat → Type) where
  circuit : CircuitDescription Op
  input : circuit.InputGate → Bool
  choices : List circuit.Gate

def Computation.trace {Op : Nat → Type} (C : Computation Op)
    (eval : ∀ {k}, Op k → Bits k → Bool) : C.circuit.Trace :=
  C.circuit.evaluate eval fun g =>
    if h : C.circuit.computed g = false then C.input ⟨g,h⟩ else false

/-- Values of the input gates in circuit order. -/
def Computation.inputBits {Op : Nat → Type} (C : Computation Op) : List Bool :=
  (List.finRange C.circuit.size).filterMap fun i =>
    if h : C.circuit.computed i = false then some (C.input ⟨i,h⟩) else none

/-- Branch outcomes in execution order, read from the trace. -/
def Computation.decisions {Op : Nat → Type} (C : Computation Op)
    (eval : ∀ {k}, Op k → Bits k → Bool) : List Bool :=
  C.choices.map (C.trace eval)

def Computation.work {Op : Nat → Type} (C : Computation Op) : Nat :=
  C.circuit.computedGates.length + C.choices.length + C.circuit.outputCount

namespace Program.History
variable {Op : Nat → Type} {n : Nat}

def assigned (h : History Op n) : Computation Op :=
  ⟨h.circuit,fun i => h.value i.val,h.choices⟩

def Valid (eval : ∀ {k}, Op k → Bits k → Bool) (h : History Op n) :=
  ∀ i, h.circuit.correctAt eval h.value i

end Program.History
def Program.unroll {Op : Nat → Type} (q : Program.State Op) := q.history.assigned

/-- The computation induced by a successful closed evaluation of F(x). -/
def Program.Description.unroll (F : Program.Description) (x : Program.Word) :=
  (F.run x).map fun h => h.2.assigned

end Verity
