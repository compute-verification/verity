import Constructions.Link
import Bytes
import NetworkVerifier.Certificate

/- The one-lane Core example specializes to one frame per bucket.
   Compare the exact message to be signed. Authentication is external. -/
open NetworkVerifier
namespace Verity.Link

def headOf {k : Nat} (window : Nat) (slots : Fin 32 → Option (Bits k)) : Except String RecordHead := do
  let p : Params := ⟨32,1,(k+7)/8,1,2⟩
  let grid := Array.ofFn fun i => #[(slots i).map bytesOfBits]
  recordHead "0" .egress window grid none p (← parametersDigest p none) true

def message (key session salt : ByteArray) (h : RecordHead) : Except String ByteArray := do
  unless salt.size == saltBytes do throw "certificate salt"
  certificateMessage key session h.link h.direction h.window (certificateDigest salt (← h.digest))

/-- The verifier computes its target independently. Only the attester
    observes the message for this window. Delivery is assumed authentic. -/
def certificate : Protocol (fun | .attester 1 => Bits 512 | _ => Unit) (Period.Report ByteArray) Done :=
  Network.protocol 512 (fun _ b => .pure b) (fun expected b => bytesOfBits b == expected)

end Verity.Link
