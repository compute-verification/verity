module

public import PouwPearlPlus.Load

/-!
# PoUW, the epoch's coins from the first challenge

One definition for the boundary and the honest prover: the coins, their commitment and the salt coin's opening.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

/-- **The verifier's randomness for an epoch's two coins**, in the order the deployed in-process challenger reads it
(`verifier/coins.py`, `Challenger`: for each label of `LABELS`, the coin's 32 bytes, then its leaf's 192 hiding bytes):
the salt coin, then the sampling coin. -/
structure Coins where
  salt : ByteArray
  saltHiding : ByteArray
  draw : ByteArray
  drawHiding : ByteArray

/-- The challenger's 448 bytes, split. -/
def Coins.split? (b : ByteArray) : Option Coins :=
  if b.size = 448 then some ⟨b.extract 0 32, b.extract 32 224, b.extract 224 256, b.extract 256 448⟩ else none

/-- **The coins of a first challenge**: its 224 bytes are the salt coin and its hiding bytes, and the sampling coin, which
no Pearl+ run opens, is 224 zero bytes. -/
def Coins.ofChallenge? (challenge : ByteArray) : Option Coins :=
  if challenge.size = 224 then Coins.split? (challenge ++ ⟨Array.replicate 224 0⟩) else none

/-- The sampling coin's leaf of the coin tree, the salt coin's opening's one sibling. -/
def Coins.sibling (k : Coins) (epoch : Nat) : ByteArray :=
  (PouwCommit.coinDomain epoch).leaf 1 PouwCommit.SCHEME (PouwCommit.leafValue k.draw k.drawHiding)

/-- The epoch's coin commitment, as the challenger publishes it: the coin tree's root over the two coins' leaves. -/
def Coins.commitment (k : Coins) (epoch : Nat) : PouwCommit.CoinCommitment :=
  ⟨epoch, (PouwCommit.coinDomain epoch).node 0 0
    ((PouwCommit.coinDomain epoch).leaf 0 PouwCommit.SCHEME (PouwCommit.leafValue k.salt k.saltHiding)) (k.sibling epoch)⟩

/-- The salt coin's opening after `after`, which a prover holding the challenge forms. -/
def Coins.opening (k : Coins) (epoch : Nat) (after : ByteArray) : PouwCommit.CoinOpening :=
  ⟨epoch, "salt", after, k.salt, k.saltHiding, [k.sibling epoch]⟩

end Verity.Constructions.PearlPlus
