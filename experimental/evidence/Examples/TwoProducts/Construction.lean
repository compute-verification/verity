import evidence.Examples.TwoProducts.Arithmetic
import evidence.Examples.TwoProducts.Exchange

/-! A single ordinary graph. The arithmetic compiler adds the perturbations.
    The interaction determines how many challenges and replies are exchanged. -/
set_option autoImplicit false
namespace Demo
open Rounds

abbrev Row := Bool → Bool
def bits (x : Triple) : Verity.Bits 3 := #v[x.1, x.2.1, x.2.2].get

/-- Name the two output wires false and true, as in the joint bound. -/
def two : Program (Fin 3) Bool :=
  (mulRow 2).pipe (.ret fun j => if j then 1 else 0)

def multiply (x : Triple) := evaluate two (bits x)
def challenged (x c : Triple) := force two (bits x) (bits c)

variable {w : Nat} (H : Triple → Row → Digest w)

def hashed := challenged |> mapResponse H
def audit := hashed H |> digestRound

def protocol := finish (audit H)
def twice := finish ((audit H).pipe (audit H))

def recursive (p : Inner) (commit : Recursion.Commit) (outer : Graph.Outer Input) :
    Except String (Graph Input 1) := do
  let hidden ← (normalize p).conceal .blind commit
  hidden.recurse outer

end Demo
