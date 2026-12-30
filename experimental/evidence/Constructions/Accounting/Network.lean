module

public import evidence.legacy.Verity
public import evidence.Constructions.Link
public import verity.protocols.Encoding
public import NetworkVerifier.Certificate

@[expose] public section

/- The one-lane Core example specializes to one frame per bucket.
   Compare the exact message to be signed. Authentication is external. -/
open NetworkVerifier
namespace Verity.Link

def headOf {k : Nat} (window : Nat) (slots : Fin 32 → Option (Bits k)) : Except String RecordHead := do
  let p : Params := ⟨32,1,(k+7)/8,1,2⟩
  let grid := Array.ofFn fun i => #[(slots i).map Bits.toBytes]
  recordHead "0" .egress window grid none p (← parametersDigest p none) true

def message (key session salt : ByteArray) (h : RecordHead) : Except String ByteArray := do
  unless salt.size == saltBytes do throw "certificate salt"
  certificateMessage key session h.link h.direction h.window (certificateDigest salt (← h.digest))

/-- The verifier computes its target independently. Only the attester
    observes the message for this window. Delivery is assumed authentic. -/
def certificate {I : Exchange.Inputs} (target : I Exchange.verifier → ByteArray)
    (report : I Exchange.networkAttester → Bits 512) : Exchange.Script I Unit :=
  discard <| Exchange.checkedMessage Exchange.networkAttester (pure fun x => .pure (report x))
    (pure fun b expected => Bits.toBytes b == target expected)

end Verity.Link
