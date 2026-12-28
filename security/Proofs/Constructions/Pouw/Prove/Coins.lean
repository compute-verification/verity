import PouwPearlPlus.Load

/-!
# The epoch's coins, from the challenge

The deployed in-process challenger (`verifier/coins.py`, `Challenger`) reads 448 uniform bytes: the salt coin (32), its
hiding salt (192), the draw coin (32) and its hiding salt (192). It publishes the root of the two-leaf tree over them and
later opens the salt coin. `coins` is that function of the 448 bytes, at epoch 0. A Pearl+ run never opens the draw coin.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Prove

open PouwCommit PouwVerifier.PearlPlus
open Lean (Json)

/-- The bytes `coins` reads. -/
def COINS_BYTES : Nat := LABELS.length * (COIN_BYTES + HM96_SALT)

/-- The commitment to the epoch's two coins, and the salt coin's opening after the operands' root it is given. The
verifier's `epochSalt` accepts the opening against the commitment. -/
def coins (challenge : ByteArray) : Except String (CoinCommitment × (ByteArray → CoinOpening)) := do
  if challenge.size != COINS_BYTES then throw s!"the challenge is {COINS_BYTES} bytes"
  let part (i at_ n : Nat) := let o := i * (COIN_BYTES + HM96_SALT) + at_; challenge.extract o (o + n)
  let d := coinDomain 0
  let leaves := (Array.range LABELS.length).map fun i =>
    d.leaf i SCHEME (leafValue (part i 0 COIN_BYTES) (part i COIN_BYTES HM96_SALT))
  let levels := d.fv3.levels leaves
  pure (⟨0, d.fv3.root leaves⟩,
    fun after => ⟨0, "salt", after, part 0 0 COIN_BYTES, part 0 COIN_BYTES HM96_SALT, (Flock.FV3.path levels 0).toList⟩)

/-- What `CoinCommitment.ofJson` reads. -/
def commitmentJson (c : CoinCommitment) : Json :=
  Json.mkObj [("scheme", .str SCHEME), ("epoch", .num ⟨c.epoch, 0⟩), ("root", .str (hex c.root))]

/-- What `CoinOpening.ofJson` reads. -/
def openingJson (o : CoinOpening) : Json :=
  Json.mkObj [("epoch", .num ⟨o.epoch, 0⟩), ("label", .str o.label), ("after", .str (hex o.after)),
    ("coin", .str (hex o.coin)), ("salt", .str (hex o.salt)), ("path", .arr (o.path.map fun p => .str (hex p)).toArray)]

end Verity.Constructions.Pouw.Prove
