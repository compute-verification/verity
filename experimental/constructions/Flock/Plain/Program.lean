module

public import verity.Layout
public import verity.Named
public import verity.Projection

@[expose] public section

/- A placed program uses ordinary functions on fixed-width bundles. The two
   views of its annotations have different consumers. -/
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow

inductive Party where
  | prover | verifier
  deriving DecidableEq, Repr

inductive Tag where
  | name (label : String)
  | owner (party : Party)

abbrev Op (I O : Type) := (I → Bool) → Thunk (O → Bool)
abbrev Flow (A B : Type) [Layout A] [Layout B] := Typed Op Tag A B

variable {I O : Type}
def named (label : String) (p : Program Op Tag I O) := p.annotate (.name label)
def atParty (who : Party) (p : Program Op Tag I O) := place (.owner who) p
def placed (p : Program Op Tag I O) :=
  p.filterMapAnnotations fun | .owner l => some l | .name _ => none
def calls (p : Program Op Tag I O) :=
  p.filterMapAnnotations fun | .name s => some s | .owner _ => none

def eval (op : Op I O) (x : I → Bool) : O → Bool := (op x).get

/-- This is Layout.lift with the application of f evaluated before returning
    a bit reader. A partially applied lift can recompute f at every port. -/
@[noinline] def applyLocal {A B : Type} [Layout A] [Layout B] (f : A → B) :
    Op (Wires A) (Wires B) := fun x => Thunk.pure (Layout.encode (f (Layout.decode x)))

def compute {A B : Type} [Layout A] [Layout B] (f : A → B) : Flow A B :=
  .prim (applyLocal f)

def run (p : Program Op Tag I O) (x : I → Bool) : O → Bool :=
  p.run (m := Id) eval id x

theorem run_compute {A B : Type} [Layout A] [Layout B] (f : A → B) (a : A) :
    run (compute f) (Layout.encode a) = Layout.encode (f a) :=
  Layout.lift_encode f a

end Constructions.Flock.Plain
