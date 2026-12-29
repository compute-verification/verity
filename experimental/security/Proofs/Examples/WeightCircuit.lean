module

public import security.Proofs.Examples.Boolean

@[expose] public section

/- Two one-bit MACs over GF(2). The first weight is θ, the second θ XOR x.
   This separates free access to raw inputs from free recomputation. -/
set_option autoImplicit false
namespace Verity.Example.Weights
open Binary

abbrev Input := Bool × Bool × Bool
def free (w : Input) (i : Fin 3) := if i = 0 then w.1 else if i = 1 then w.2.1 else w.2.2

def actual : CircuitDescription Op where
  size := 8
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => .input
    | ⟨3,_⟩ => .apply .add (fun i => if i = 0 then 0 else 1)
    | ⟨4,_⟩ => .apply .mul (fun i => if i = 0 then 0 else 1)
    | ⟨5,_⟩ => .apply .add (fun i => if i = 0 then 4 else 2)
    | ⟨6,_⟩ => .apply .mul (fun i => if i = 0 then 3 else 2)
    | ⟨7,_⟩ => .apply .add (fun i => if i = 0 then 6 else 5)
  outputCount := 1
  output _ := 7

scoped instance instNeZeroNatSizeOpActual : NeZero actual.size := ⟨by decide⟩

def cost (i : Fin 2) : List actual.Gate := if i = 0 then [4,5] else [6,7]
def weight (i : Fin 2) (_ : Fin 1) : actual.Gate := if i = 0 then 0 else 3

def raw (w : Input) (i : actual.Gate) := free w ⟨i.val % 3,by omega⟩
def τ (w : Input) := actual.evaluate eval (raw w)

end Verity.Example.Weights
