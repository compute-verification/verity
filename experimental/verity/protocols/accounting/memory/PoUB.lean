import verity.protocols.accounting.Attestation

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {seedBits receiptBits challengeBits openingBits : Nat}

/-- Proof of useful bandwidth. The seed starts the pass. The memory attester
    receives the receipt before choosing which position to open. Its check
    may also depend on earlier messages visible to the attester. -/
def poub (chooseSeed : Expr (I memoryAttester → Bits seedBits))
    (makeReceipt : Bits seedBits → I prover → Message receiptBits)
    (chooseOpening : Bits seedBits → Bits receiptBits → I memoryAttester → Bits challengeBits)
    (makeOpening : Bits seedBits → Bits challengeBits → I prover → Message openingBits)
    (verifyPass : Expr (Bits seedBits → Bits receiptBits → Bits challengeBits → Bits openingBits →
      I memoryAttester → Bool)) : Script I Unit := do
  let seed ← message memoryAttester [prover] ((fun f x => Thunk.pure (f x)) <$> chooseSeed)
  let receipt ← message prover [memoryAttester] (makeReceipt <$> seed)
  let openingChallenge ← message memoryAttester [prover]
    ((fun s r x => Thunk.pure (chooseOpening s r x)) <$> seed <*> receipt)
  let opening ← message prover [memoryAttester] (makeOpening <$> seed <*> openingChallenge)
  memoryReport (verifyPass <*> seed <*> receipt <*> openingChallenge <*> opening)

end Exchange
