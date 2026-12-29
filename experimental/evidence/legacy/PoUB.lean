module

public import evidence.legacy.Attestation

@[expose] public section

namespace Exchange
open Verity (Bits Packed)

variable {I : Inputs} {seedBits receiptBits challengeBits openingBits : Nat}

/-- Proof of useful bandwidth. The seed starts the pass. The memory attester
    receives the receipt before choosing which position to open. Its check
    may also depend on earlier messages visible to the attester. -/
def poub {v : Party} (p attester : Party) (chooseSeed : Expr (I attester → Bits seedBits))
    (makeReceipt : Bits seedBits → I p → Packed receiptBits)
    (chooseOpening : Bits seedBits → Bits receiptBits → I attester → Bits challengeBits)
    (makeOpening : Bits seedBits → Bits challengeBits → I p → Packed openingBits)
    (verifyPass : Expr (Bits seedBits → Bits receiptBits → Bits challengeBits → Bits openingBits →
      I attester → Bool)) : Build I v Unit := do
  let seed ← message attester [p] ((fun f x => Thunk.pure (f x)) <$> chooseSeed)
  let receipt ← message p [attester] (makeReceipt <$> seed)
  let openingChallenge ← message attester [p]
    ((fun s r x => Thunk.pure (chooseOpening s r x)) <$> seed <*> receipt)
  let opening ← message p [attester] (makeOpening <$> seed <*> openingChallenge)
  memoryReport attester (verifyPass <*> seed <*> receipt <*> openingChallenge <*> opening)

end Exchange
