/-
SPOT's run as a spec, whose last round is SPOT's check (`Sampled.protocol`). The prover sends the registration record;
the verifier's device, the challenger, answers its signed record of the sample's coins released after the record's
digest; the prover sends the evidence and the blobs; and the verifier's bit is SPOT's check, called once, on the case
the parameters and those messages make, where the evidence's coins are the record the device answered.
-/
module

public import VStarRecursive.Sampled
public import CoreProtocol.ProtocolSpec
meta import VStarRecursive.Sampled
meta import CoreProtocol.ProtocolSpec

@[expose] public section

namespace VStar.Recursive.SampledRun

open Lean (Json)
open Flock (V)
open Core (Held Order Spec Hosted)

/-- The verifier's device's function that gives the sample's coins, of `{"after"}`: the challenger's signed record of
the coins it released after `after`, the registration record's digest, as the evidence's `coins` carries it. -/
def COINS : String := "coins-record"

/-! The places of the run's messages. -/

def RECORD : Nat := 0

def COINS_AT : Nat := 1

def EVIDENCE : Nat := 2

def BLOBS : Nat := 3

/-- What the verifier hands its device (`COINS`): the registration record's digest (`Spot.OneStage.commitmentOf`). -/
def asked (record : ByteArray) : V ByteArray := do
  let c ← (Spot.OneStage.commitmentOf record).mapError (s!"{Sampled.PROTOCOL}: reject: commitment: {·}")
  pure (Json.mkObj [("after", .str (Flock.hexOf c.digest))]).compress.toUTF8

def COINS_HELD : String := "spot-coins: the evidence's coins are not the challenger's record the verifier's device answered"

/-- The refusal of evidence `evidence` whose `coins` is not the device's answer `coins` (`COINS_HELD`). -/
def coinsReason (evidence coins : ByteArray) : Option String :=
  let same : V Bool := do
    let e ← Core.canonicalJson evidence
    pure ((← Flock.canon (e.getObjValD "coins")) == (← Flock.canon (← Core.canonicalJson coins)))
  match same with
  | .ok true => none
  | _ => some COINS_HELD

/-- **The last round.** The evidence's coins are the device's record, and SPOT's check accepts the case of the
parameters `pp`, the registration record, the evidence and the blobs, and publishes the statement `x`. -/
def check (pp : ByteArray) (x : Json) (held : Held) : V Unit := do
  if let some why := coinsReason (held.bytes EVIDENCE) (held.bytes COINS_AT) then throw why
  Core.Protocol.accepted
    (Sampled.protocol.answer pp (held.bytes RECORD) (held.bytes EVIDENCE) (← Core.Protocol.unframe (held.bytes BLOBS))) x

/-- **The order.** The prover sends the registration record; the verifier's device answers the challenger's record of
the coins released after its digest (`COINS`); the prover sends the evidence, then the blobs as one message; the
verifier's bit is `check`. A record that does not parse is refused before the device is asked. -/
def order (pp : ByteArray) (x : Json) : Order Core.Protocol.Given :=
  .round (Core.Protocol.sent fun g => pure g.commitment) fun record =>
  match asked (record.getD .empty) with
  | .error why => .last fun _ => throw why
  | .ok a =>
    .round { sender := .verifier, receivers := [.prover], size := Core.Protocol.MOST, exact := false,
             program := some COINS, compute := fun _ => pure a } fun _ =>
    .round (Core.Protocol.sent fun g => pure g.evidence) fun _ =>
    .round (Core.Protocol.sent fun g => pure (Core.Protocol.frame g.blobs)) fun _ =>
    .last fun view => check pp x view.held

/-- **SPOT's run as a spec**, under SPOT's id: the parameters are SPOT's, as canonical JSON, the statement what its
check publishes (`Core.Protocol.outputs`), and the prover is given the registration record, the evidence and the
blobs (`Core.Protocol.Given`). -/
def spec : Spec where
  id := Sampled.PROTOCOL
  Params := ByteArray
  Statement := Json
  Input := Core.Protocol.Given
  parties := [.prover, .verifier]
  order := order

def hosted : Hosted where
  spec := spec
  params j := do pure (← Flock.canon j).toUTF8
  statement j := pure j
  input := Core.Protocol.given

/-- The run's case as a list's entry reads it: the parameters, the registration record and the evidence. -/
def case (pp : ByteArray) (held : Held) : V (ByteArray × ByteArray × ByteArray) :=
  pure (pp, held.bytes RECORD, held.bytes EVIDENCE)

#guard spec.id == Sampled.protocol.id && spec.parties == [.prover, .verifier]
#guard coinsReason "{\"coins\":{\"a\":1},\"x\":0}".toUTF8 "{\"a\":1}".toUTF8 == none
#guard coinsReason "{\"coins\":{\"a\":1},\"x\":0}".toUTF8 "{\"a\":2}".toUTF8 == some COINS_HELD
#guard coinsReason "{\"x\":0}".toUTF8 "{\"a\":1}".toUTF8 == some COINS_HELD
#guard (asked "[]".toUTF8).toOption.isNone
#guard (asked "{}".toUTF8).toOption.isSome

end VStar.Recursive.SampledRun
