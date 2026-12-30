module

public import Proofs.Constructions.PearlPlus.Coins
meta import Proofs.Constructions.PearlPlus.Coins

/-!
# The epoch's coins, from the challenge

The deployed in-process challenger (`verifier/coins.py`, `Challenger`) reads 448 uniform bytes: the salt coin (32), its
hiding salt (192), the draw coin (32) and its hiding salt (192). It publishes the root of the two-leaf tree over them and
later opens the salt coin. `coins` is that function of the 448 bytes, at epoch 0, by the boundary's own definition
(`Coins`). A Pearl+ run never opens the draw coin,
so the verifier's first message is the first 224 bytes alone and the rest are zero (`epoch`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwCommit PouwVerifier.PearlPlus
open Lean (Json)

/-- The commitment to the epoch's two coins, and the salt coin's opening after the operands' root it is given, from the
challenger's 448 bytes (`Coins.split?`). -/
def coins (bytes : ByteArray) : Except String (CoinCommitment × (ByteArray → CoinOpening)) :=
  match Coins.split? bytes with
  | some k => pure (k.commitment 0, k.opening 0)
  | none => throw "the challenger reads 448 bytes"

/-- The bytes of the verifier's first message: the salt coin and its hiding salt. -/
def CHALLENGE_BYTES : Nat := COIN_BYTES + HM96_SALT

/-- The epoch's commitment and salt-coin opening from the verifier's first message (`Coins.ofChallenge?`). -/
def epoch (challenge : ByteArray) : Except String (CoinCommitment × (ByteArray → CoinOpening)) :=
  match Coins.ofChallenge? challenge with
  | some k => pure (k.commitment 0, k.opening 0)
  | none => throw s!"the challenge is {CHALLENGE_BYTES} bytes"

-- The deployed check accepts the opening after the root it is given, and refuses it after another.
#guard
  let root : ByteArray := ⟨Array.replicate 64 7⟩
  match epoch ⟨(Array.range CHALLENGE_BYTES).map (·.toUInt8)⟩ with
  | .ok (c, opening) => (coinReason c (opening root) "salt" root).toOption == some none &&
      ((coinReason c (opening .empty) "salt" root).toOption.bind id).isSome
  | .error _ => false

/-- What `CoinCommitment.ofJson` reads. -/
def commitmentJson (c : CoinCommitment) : Json :=
  Json.mkObj [("scheme", .str SCHEME), ("epoch", .num ⟨c.epoch, 0⟩), ("root", .str (hex c.root))]

/-- What `CoinOpening.ofJson` reads. -/
def openingJson (o : CoinOpening) : Json :=
  Json.mkObj [("epoch", .num ⟨o.epoch, 0⟩), ("label", .str o.label), ("after", .str (hex o.after)),
    ("coin", .str (hex o.coin)), ("salt", .str (hex o.salt)), ("path", .arr (o.path.map fun p => .str (hex p)).toArray)]

end Verity.Constructions.PearlPlus.Prove
