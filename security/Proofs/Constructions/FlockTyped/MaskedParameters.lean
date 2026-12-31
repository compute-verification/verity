module

public import Flock.Zk
public import constructions.FlockTyped.OpeningPaths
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

def sizedTau (t : Word) (s : List Bool) : ByteDigest 64 := ⟨hmTau t s, sha512_size _⟩

/-- Execute the verified path check with native SHA and HM96. Outside
the protocol the circuit also explicitly rejects a wrong cap size. -/
def nativePath : CheckPath (ByteDigest 64) :=
  fun cap c d w i row salt path =>
    cap.length == 2^c && opens sizedNode sizedLeaf 1536 cap c d w i row salt path

end Constructions.FlockTyped.Deployed
