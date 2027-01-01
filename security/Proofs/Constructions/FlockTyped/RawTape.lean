module
public import Proofs.Constructions.FlockTyped.StreamVerifier

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common

namespace Deployed
open _root_.Flock (F128)
variable (S : Constraints)

/-- Read the verifier's sends directly from its request. Empty replies
suffice because the request ignores their contents (session_sends). -/
def challengeTape (c : SessionCoins F128 S) : Message :=
  (sessionRequest S c).sentStream (fun _ => [])

def challengeBits : Nat := (challengeTape S (zeroCoins S)).length

/-- Public projection fixes the order. Each send reads one tape bit.
No challenge decoder is needed during communication. -/
def tapeSession (limit : Nat) (bs : Message) :=
  supply none (projectedSession S limit (zeroCoins S)) bs

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "shape" => constraints C s least

/-- Conduct the conversation directly from the random bit string.
Decode challenges only for the final check. No randomness is revealed
to the prover except at the sends of the projected request. -/
def tapeVerifier (limit : Nat) (bs : Message) : Endpoint Party Bool Bool :=
  if bs.length = challengeBits shape then
    tapeSession shape limit bs >>= fun ms =>
      .done (((readSessionCoins numberCodec 128 shape).all bs).any fun c => checkBits C s least (c,ms))
  else .done false

/-- Reject incorrectly sized challenge tapes and replay the delivered
bits using the exact challenge decoder. -/
def verifyTape (t : Message × Message) : Bool :=
  decide (t.1.length = challengeBits shape) &&
    ((readSessionCoins numberCodec 128 shape).all t.1).any (fun c => verifyStream C s least c t.2)

end Deployed
end Constructions.FlockTyped
