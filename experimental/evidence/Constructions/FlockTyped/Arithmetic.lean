import constructions.FlockTyped.Arithmetic
import verity.circuits.Serialization
import verity.circuits.Traversal

/-! Shared checks on persisted field programs. -/
set_option autoImplicit false
namespace FlockTest
open Verity Verity.Circuit Constructions.FlockTyped Constructions.FlockTyped.Arithmetic

def tokenOp {E : Type} [Zero E] [Add E] [Mul E] {n} (g : Gate n) (x : Fin n → Bool ⊕ E) : Bool ⊕ E :=
  letI : Inhabited E := ⟨0⟩
  .inr (eval g fun i => match x i with | .inr e => e | .inl _ => panic! "flag as scalar")

def loadArithmetic {E : Type} [Zero E] [Add E] [Mul E] {I O : Shape}
    (src : Arithmetic.Circuit I O) (tags : List Nat) :
    Except String (Arithmetic.Circuit I O × Nat × Nat × ((I.Pos → E) → Except String (O.Pos → E))) := do
  let bytes := src.serialize
  let some p := Program.deserialize (Op := Gate) (I := I) (O := O) bytes
    | throw "invalid program"
  let ports := List.ofFn O.order.name
  let some ⟨d,_⟩ := p.unroll ports [] | throw "unrolling failed"
  unless d.calls.map (·.tag) == tags do throw "call order mismatch"
  return (p,bytes.size,d.size,fun x => do
    let some t := p.execute tokenOp ports (Sum.inr ∘ x) | throw "execution failed"
    unless t.advice? == some [] && d.calls == t.circuit.calls && d.size == t.circuit.size do
      throw "trace or calls differ"
    if h : O.order.size = t.circuit.outputCount then
      let ys ← Vector.ofFnM fun i : Fin O.order.size => do
        let .inr v := t.trace (t.circuit.output (Fin.cast h i)) | throw "flag as result"
        pure v
      return fun i => ys[O.order.index i]
    else throw "wrong number of output ports")

def persisted {E : Type} [Zero E] [Add E] [Mul E] {α : Type} {I O : Shape} (src : Arithmetic.Circuit I O) (tags : List Nat)
    (use : Arithmetic.Circuit I O → ((I.Pos → E) → IO (O.Pos → E)) → IO α) : IO α := do
  match loadArithmetic (E := E) src tags with
  | .error err => throw (.userError err)
  | .ok (p,size,count,execute) =>
    IO.println s!"Loaded {size} bytes, {count} gates and inputs."
    (← IO.getStdout).flush
    use p fun x => IO.ofExcept (execute x)

end FlockTest
