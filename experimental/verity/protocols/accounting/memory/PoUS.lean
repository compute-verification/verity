import verity.protocols.accounting.Attestation

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {addressBits responseBits : Nat}

/-- Proof of useful space. The memory attester issues an address challenge
    for each timed read. Only the one-bit report goes to the verifier. -/
def pous (count : Nat)
    (chooseAddress : Fin count → Expr (I memoryAttester → Option (Bits addressBits)))
    (respond : Bits addressBits → I prover → Message responseBits)
    (verifyResponse : Fin count → Expr (Bits addressBits → Bits responseBits →
      I memoryAttester → Bool)) : Script I Unit := do
  let mut allPassed : Expr (I memoryAttester → Bool) := pure fun _ => count > 0
  for i in List.finRange count do
    let address ← message? memoryAttester [prover] (chooseAddress i)
    let response ← message prover [memoryAttester] (respond <$> address)
    let passed := verifyResponse i <*> address <*> response
    allPassed := (fun f g x => f x && g x) <$> allPassed <*> passed
  memoryReport allPassed

end Exchange
