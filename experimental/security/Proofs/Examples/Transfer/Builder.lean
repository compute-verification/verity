module

public import security.Proofs.Examples.Transfer.Product
public import security.Proofs.Complexity.Layer

@[expose] public section

set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Program CircuitDescription
variable {W I : Type}
variable {n : Nat}
def layer (a b : Fin n → I) (X : W → I → Bool) (w : W) : Fin n ⊕ I → Bool :=
  Sum.elim (fun i => !(X w (a i) && X w (b i))) (X w)

/-- Compute n NANDs in parallel, retaining the input wires. -/
theorem make (a b : Fin n → I) (X : W → I → Bool)
    (ports : List I) (cover : ∀ i, i ∈ ports) :
    X ⟶[BitOp.eval,fun _ => True,n] layer a b X := by
  exact Complexity.binaryLayer BitOp.eval .nand a b X ports cover

end Verity.Transfer.FullHash
