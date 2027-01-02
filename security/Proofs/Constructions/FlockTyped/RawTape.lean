module
public import Proofs.Constructions.FlockTyped.WireMaskedReplay

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

/-- Conduct the conversation directly from the random bit string.
Decode challenges only for the final check. No randomness is revealed
to the prover except at the sends of the projected request. -/
def tapeVerifier (limit : Nat) (bs : Message) : Endpoint Party Bool Bool :=
  if bs.length = challengeBits shape then
    supply none (projectedSession shape limit (zeroCoins shape)) bs >>= fun ms =>
      .done (ms.any (verifyMessages setup s bs))
  else .done false

/-- Reject incorrectly sized challenge tapes and replay the delivered
bits at the public offsets with the same message check as the live receiver. -/
def verifyTape (t : Message × Message) : Bool :=
  decide (t.1.length = challengeBits shape) &&
    ((Frame.replyBits 128 512 1536 shape).splitExact t.2).any (verifyMessages setup s t.1)

/-- The masked format changes the request and check. It uses the same
rule for releasing challenges and rejecting a malformed tape. -/
def maskedTapeVerifier (limit : Nat) (bs : Message) : Endpoint Party Bool Bool :=
  if bs.length = maskedChallengeBits shape then
    supply none (projectedMaskedSession shape limit (zeroMaskedCoins shape)) bs >>= fun ms =>
      .done (ms.any (verifyMaskedMessages setup s bs))
  else .done false

/-- Replay the same endpoint, supplying only the actual received bits. -/
def verifyMaskedTape (limit : Nat) (t : Message × Message) : Bool :=
  (fromInputs prover (maskedTapeVerifier C s least limit t.1) t.2).getD false

end Constructions.FlockTyped.Deployed
