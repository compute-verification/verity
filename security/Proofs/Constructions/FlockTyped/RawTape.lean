module

public import constructions.FlockTyped.LinkProgram
public import Proofs.Constructions.FlockTyped.SkipProgram
public import Proofs.Constructions.FlockTyped.FieldSlices
public import Proofs.Constructions.FlockTyped.WireEquations
public import Proofs.Constructions.FlockTyped.OpeningLayout
public import Proofs.Constructions.FlockTyped.SessionChecks
public import Proofs.Constructions.FlockTyped.ChallengeWidth
public import constructions.FlockTyped.SwitchVerifier

/-! Both verifier endpoints take only the public constraints, a per-reply
bit limit and the verifier's challenges. Replay retains the original reply
bits so both repetitions check paths against the same commitment. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds Common
open _root_.Flock (F128)

/-- Defer both table checks to finishTables, where they share the transcript. -/
def replayMessages (S : Constraints) (ms : List Message)
    (m : SessionResponse (ByteDigest 64) F128 F128 S) (c : SessionCoins F128 S) :=
  Plain.replayWith circuitLagrange circuitSkip pinned circuitPacking omega low S m c (schedule S.m) (Link.claims S c.points)
    (finishTables false ms (plainIndices S ms) (schedule S.m) c.first.opening c.second.opening) (fun _ _ _ => true)

def replayMaskedMessages (S : Constraints) (ms : List Message)
    (m : MaskedSessionResponse (ByteDigest 64) F128 S) (c : MaskedSessionCoins F128 S) :=
  let finish := finishTables true ms (maskedIndices S ms) (hiddenSchedule S.m)
    c.first.opening.opening c.second.opening.opening
  maskedChecks m c finish fun w r k o =>
    checkMaskedWith lagrange skip pinned circuitPacking omega _root_.Flock.Zk.PAD_C
      sizedNode sizedLeaf tauProgram 1536 innerPoint low S w.val m.root (link S c.points) r k o
      (tableParts circuitPacking S (foldedRow lagrange S)) Wide.tabulate pathProgram (fun _ => true)
      (fun cs a b => Switch.checkClaims circuitPacking S a b cs (tableParts circuitPacking S (foldedRow lagrange S)).form)

variable (S : Constraints)

def verifyMessages (drawn : Message) (ms : List Message) : Bool :=
  decideFramed (challengeBits S) (plainFraming S).tests (Draws.session (Format.number wireNumber 128) S)
    (Format.session wireNumber 128 wireDigest 512 S).parse (replayMessages S ms) drawn ms

def verifyMaskedMessages (drawn : Message) (ms : List Message) : Bool :=
  decideFramed (maskedChallengeBits S) (maskedFraming S).tests
    (Draws.maskedSession (Format.number wireNumber 128) S)
    (Format.maskedSession wireNumber 128 wireDigest 512 S).parse (replayMaskedMessages S ms) drawn ms

/-- An interactive verifier already has its challenges. Parse the
delivered replies once and keep their bits for the shared path checks. -/
def checkBits (t : SessionCoins F128 S × Option (List Message)) : Bool :=
  t.2.any fun ms => (Replies.all (Format.session wireNumber 128 wireDigest 512 S).parse ms).any fun m =>
    replayMessages S ms m t.1

/-- Projection determines the front and lane traffic. The framing
circuits still decide where each variable-length reply ends. -/
def projectedVerifier (limit : Nat) (c : SessionCoins F128 S) : Endpoint Party Bool Bool :=
  projectedSession S limit c >>= fun ms => .done (checkBits S (c,ms))

/-- A verifier with a per-reply budget. It reads the challenge bits from
the public request and rejects incomplete replies. -/
def projectedMaskedVerifier (limit : Nat) (c : MaskedSessionCoins F128 S) :
    Endpoint Party Bool Bool :=
  projectedMaskedSession S limit c >>= fun ms =>
    .done (ms.any (verifyMaskedMessages S (maskedChallengeTape S c)))

/-- Conduct the conversation directly from the random bit string.
Decode challenges only for the final check. No randomness is revealed
to the prover except at the sends of the projected request. -/
def tapeVerifier (limit : Nat) (bs : Message) : Endpoint Party Bool Bool :=
  if bs.length = challengeBits S then
    supply none (projectedSession S limit (zeroCoins S)) bs >>= fun ms =>
      .done (ms.any (verifyMessages S bs))
  else .done false

/-- The masked format changes the request and check. It uses the same
rule for releasing challenges and rejecting a malformed tape. -/
def maskedTapeVerifier (limit : Nat) (bs : Message) : Endpoint Party Bool Bool :=
  if bs.length = maskedChallengeBits S then
    supply none (projectedMaskedSession S limit (zeroMaskedCoins S)) bs >>= fun ms =>
      .done (ms.any (verifyMaskedMessages S bs))
  else .done false

end Constructions.FlockTyped.Deployed
