import evidence.Examples.TwoProducts.Lower
import verity.protocols.Message

/-! A row is a parallel map of one scalar multiplication. The input wiring
    chooses which occurrences share an operand. Lowering preserves that wiring. -/
set_option autoImplicit false
namespace Demo
open Verity

inductive Op : Nat → Type → Type where
  | mul : Op 2 Unit
  | add : Op 2 Unit

abbrev Program := Dataflow.PureGraph Op

def binary (op : Op 2 Unit) : Program (Fin 2) Unit :=
  .letMany op id (.ret Sum.inr)

/-- Input 0 is shared. Column j gets input j+1 on the right. -/
def mulRow (n : Nat) : Program (Fin (n+1)) (Fin n) :=
  let cols := (binary .mul).map n
  (cols.rewire fun (j,i) => if i = 0 then 0 else j.succ).pipe (.ret fun j => (j, ()))

def ordinary : ∀ {n K}, Op n K → Bits n → K → Bool
  | _, _, .mul, x, _ => x 0 && x 1
  | _, _, .add, x, _ => x 0 ^^ x 1

variable {I J O : Type}

def evaluate (p : Program I O) := Dataflow.evalPure ordinary id p

namespace Mask
/-- One wire represents the perturbed bit and its correction. -/
structure Wire where
  shifted : Bool
  correction : Bool

def input (x c : Bool) : Wire := ⟨x ^^ c, c⟩
def value (x : Wire) := x.shifted ^^ x.correction

def mul (x y : Wire) : Wire :=
  let a := x.shifted
  let b := y.shifted
  let s := x.correction
  let t := y.correction
  ⟨a && b, (a && t) ^^ (s && b) ^^ (s && t)⟩

def add (x y : Wire) : Wire :=
  ⟨x.shifted ^^ y.shifted, x.correction ^^ y.correction⟩

abbrev Local (n : Nat) (K : Type) := (Fin n → Wire) → K → Wire
def gate (op : Wire → Wire → Wire) : Dataflow.PureGraph Local (Fin 2) Unit :=
  .letMany (n := 2) (k := Unit) (fun x => let z := op (x 0) (x 1); fun _ => z) id (.ret Sum.inr)

def rule : ∀ {n K}, Op n K → Dataflow.PureGraph Local (Fin n) K
  | _, _, .mul => gate mul
  | _, _, .add => gate add

def compile (p : Program I O) := Dataflow.lower rule p

def run (p : Dataflow.PureGraph Local I O) :=
  Dataflow.evalPure (fun f => f) value p

/-- Materialize the perturbed inputs once, before any fan-out. -/
def inputs {n} (x c : Bits n) : Fin n → Wire :=
  let args := Vector.ofFn fun i => input (x i) (c i)
  fun i => args[i.val]

end Mask

/-- A challenge is an ordinary input. Each requested output supplies its
    corrected value and its perturbed value, in the original output order. -/
def force {n} (p : Program (Fin n) O) (x c : Bits n) : (O → Bool) × (O → Bool) :=
  let y := Mask.run (Mask.compile p) (Mask.inputs x c)
  (Mask.value ∘ y, Mask.Wire.shifted ∘ y)

end Demo
