module

public import verity.circuits.Serialization
public import verity.circuits.Traversal

@[expose] public section
set_option autoImplicit false
namespace FlockTest
open Verity Verity.Circuit

variable {Op : Nat → Type} [GateCodec Op] {I O : Shape}

def reload (p : Program Op I O) : Option (Program Op I O) :=
  Program.deserialize p.serialize

/-- Reconstruct the executed circuit using only its branch advice. -/
def traceProgram {V : Type} [BooleanValue V] (eval : ∀ {n}, Op n → (Fin n → V) → V)
    (p : Program Op I O) (x : I.Pos → V) : IO (Nat × Nat × (O.Pos → V)) := do
  let ports := List.ofFn O.order.name
  let some t := p.execute eval ports x | throw (.userError "program execution failed")
  let some bits := t.decisionBits? | throw (.userError "invalid branch advice")
  let some d := p.unroll ports bits | throw (.userError "unrolling failed")
  unless d.size == t.circuit.size && d.calls == t.circuit.calls do
    throw (.userError "inconsistent unrolling")
  if h : O.order.size = t.circuit.outputCount then
    return (d.size, bits.length, fun j => t.trace (t.circuit.output (Fin.cast h (O.order.index j))))
  else throw (.userError "incorrect output width")

end FlockTest
