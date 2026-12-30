module

public import evidence.legacy.Attestation

@[expose] public section

namespace Exchange
open Verity (Bits Packed)

variable {I : Inputs} {addressBits responseBits : Nat}

/-- Proof of useful space. The memory attester issues an address challenge
    for each timed read. Only the one-bit report goes to the verifier. -/
def pous {v : Party} (p attester : Party) (count : Nat)
    (chooseAddress : Fin count → Expr (I attester → Option (Bits addressBits)))
    (respond : Bits addressBits → I p → Packed responseBits)
    (verifyResponse : Fin count → Expr (Bits addressBits → Bits responseBits →
      I attester → Bool)) : Build I v Unit := do
  let mut allPassed : Expr (I attester → Bool) := pure fun _ => count > 0
  for i in List.finRange count do
    let address ← message? attester [p] (chooseAddress i)
    let response ← message p [attester] (respond <$> address)
    let passed := verifyResponse i <*> address <*> response
    allPassed := (fun f g x => f x && g x) <$> allPassed <*> passed
  memoryReport attester allPassed

end Exchange
