module

public import Proofs.Constructions.FlockTyped.Example.Run
public import Proofs.Constructions.FlockTyped.MaskedParameters
public import constructions.FlockTyped.MaskedIOP
public import constructions.FlockTyped.RingSwitchTables
public import constructions.FlockTyped.MaskedConversation
public import Proofs.Constructions.FlockTyped.MessageCodecs

/-! The seven-gate statement, under a toy commitment with no security, through the table prover, Merkle compiler and
`maskedFlock` at the deployed field, domain and hashes. Its coins and the prover's tape are a fixed stream, for a run
only. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open Verity Verity.Security Deployed
open _root_.Flock (F128)

local instance : Zero F128 := ⟨F128.zero⟩

/-- A masked repetition's coins: `run`'s, the opening's at the masked schedule, the pair's and the inner argument's. -/
def maskedCoins (S : Constraints) (tag : Nat) : MaskedCoins F128 S where
  plain := { Example.repetitionCoins S tag with opening := Example.openingCoins S (tag + 100) (hiddenSchedule S.m) }
  pair := (⟨coin (tag + 200) 0, coin (tag + 200) 1⟩, ⟨coin (tag + 200) 2, coin (tag + 200) 3⟩)
  inner := ⟨coin (tag + 201) 0, coins (tag + 202) 10, coin (tag + 203) 0, coins (tag + 204) innerQueries⟩

def maskedSessionCoins (S : Constraints) : MaskedSessionCoins F128 S :=
  ⟨fun p j => coin 0 (100 * p + j), maskedCoins S 1000, maskedCoins S 2000⟩

/-- What the masked prover draws: the leaves' salts for both repetitions, the mask slot's bits, level 0's blinds and
    each repetition's pads. -/
def maskedTape (S : Constraints) (saltBits : Nat) : MaskedTape F128 S where
  salts := streamBits 0 (maskedTapeLength saltBits S.m)
  slot i := stream (2 ^ 40 + i) &&& 1 == 1
  blinds := ⟨fun e c => coin (3000 + e) c, fun l i => coin (3100 + l) i⟩
  pads r := pads (padCount S) saltBits (4000 + 10 * r.val)

/-- The compiled response on the cached block is the complete masked session on the opening. -/
theorem maskedSession_block (least saltBits : Nat) (tape : MaskedTape F128 (constraints toy statement least))
    (c : MaskedSessionCoins F128 (constraints toy statement least)) :
    (IOP.proveMasked low lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C (constraints toy statement least)
      (maskSlot toy statement) (readBlock _ (block toy statement opening)) tape c).map
      (IOP.compileMasked hmNode hmLeaf hmTau saltBits innerPoint low packing tape.salts c) =
    maskedSession circuit toyCommitment (constraints toy · least) (encode toy · least) (maskSlot toy) lagrange skip
      pinned packing omega _root_.Flock.Zk.PAD_C hmNode hmLeaf hmTau saltBits innerPoint low statement opening tape c := by
  rw [IOP.maskedSession_eq]
  rfl

/-- The native prover stores digests as byte arrays. Only the 64-byte
values decoded by the protocol can reach the verifier. -/
def wireDigest : Codec ByteArray where
  encode b := if h : b.size = 64 then digestCodec.encode ⟨b,h⟩ else []
  decode m := (digestCodec.decode m).map Subtype.val

/-- One run at 2^`least` bits, 25 or more, and `saltBits` a leaf: what `maskedFlock` decides of the honest masked
    session, or none where the prover stops. The deployed leaf takes 1536: `#eval runMasked 25 1536`. -/
def runMasked (least saltBits : Nat) (check : CheckPath ByteArray := opens hmNode hmLeaf saltBits) : IO (Option Bool) := do
  let S := constraints toy statement least
  IO.println s!"m = {S.m}, kLog = {S.kLog}, regions = {S.regions.length}"
  let c := maskedSessionCoins S
  let bits ← timed "block" fun _ => block toy statement opening
  let tape ← timed "tape" fun _ => maskedTape S saltBits
  let tables ← timed "masked tables" fun _ => IOP.proveMasked low lagrange skip pinned packing omega
    _root_.Flock.Zk.PAD_C S (maskSlot toy statement) (readBlock S bits) tape c
  let sent ← timed "masked commitments" fun _ =>
    tables.map (IOP.compileMasked hmNode hmLeaf hmTau saltBits innerPoint low packing tape.salts c)
  let some response := sent | return none
  let messages ← timed "encode replies" fun _ => maskedSessionMessages numberCodec 128 wireDigest 512 S response
  let draws := (maskedSessionDraws numberCodec 128 c).flatten
  let verify := decideMaskedSession numberCodec 128 wireDigest 512 circuit toyCommitment (constraints toy · least)
    lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C hmNode hmLeaf hmTau saltBits innerPoint low statement
    check (tableParts packing S (foldedRow lagrange S))
  let first :: rest := messages | throw (.userError "no cap")
  if verify draws ((first ++ [false]) :: rest) || verify draws ([] :: rest) then
    throw (.userError "accepted a malformed cap message")
  some <$> timed "decode and verify masked session" fun _ => verify draws messages

end Constructions.FlockTyped.Example
