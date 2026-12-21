import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat} {S : Type}

/-- The parent binds stage-one block boundaries before sampling.
    Stage one samples blocks and commits to the remaining boundaries of
    their stage-two blocks. Stage two samples from those blocks for proof.
    Each challenge supplies fresh bits to the sampling design. -/
def spot (stageOneBits stageTwoBits : Nat)
    (commit : Expr (Bits stageOneBits → I prover → Message n))
    (deriveRequest : Expr (Bits stageOneBits → Bits n → Bits stageTwoBits → Option S))
    : Script I (Expr (Option S)) := do
  let stageOneChallenge ← random stageOneBits
  let commitment ← publish (commit <*> stageOneChallenge)
  let stageTwoChallenge ← random stageTwoBits
  let request := deriveRequest <*> stageOneChallenge <*> commitment <*> stageTwoChallenge
  check ((fun x _ => x.isSome) <$> request)
  return request

end Exchange
