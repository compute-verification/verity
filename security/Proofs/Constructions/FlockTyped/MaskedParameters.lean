module

public import Flock.Zk
public import Proofs.Constructions.FlockTyped.RowHash

/-! The deployed scalar commitment and column points for masked Flock. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128)

/-- τ's leaf at the deployed scheme, on its packed word and its salt's bytes. -/
def hmTau (w : Word) (salt : List Bool) : ByteArray := _root_.Flock.Zk.tauCommitment (packing.pack w) (saltOf salt)

/-- The point of the pads' code at column j. -/
def innerPoint (j : Nat) : F128 := ⟨(j + 1).toUInt64, 0⟩

end Constructions.FlockTyped.Deployed
