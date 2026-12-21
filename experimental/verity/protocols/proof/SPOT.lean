import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat} {S : Type}

/-- The parent fixes the inputs and outputs of the stage-one blocks.
    The prover then commits to the remaining inputs and outputs of the
    stage-two blocks inside the first sample. Give the base argument
    the verifier's request and both challenges separately so a prover
    can select its witness without reading the verifier's data. -/
def spotWith {α : Type} (stageOneBits stageTwoBits : Nat)
    (commit : Expr (Bits stageOneBits → I prover → Message n))
    (deriveRequest : Expr (Bits stageOneBits → Bits n → Bits stageTwoBits → Option S))
    (base : Expr (Option S) → Expr (Bits stageOneBits) → Expr (Bits stageTwoBits) → Script I α)
    : Script I α := do
  let stageOneChallenge ← random stageOneBits
  let commitment ← publish (commit <*> stageOneChallenge)
  let stageTwoChallenge ← random stageTwoBits
  let request := deriveRequest <*> stageOneChallenge <*> commitment <*> stageTwoChallenge
  check ((fun x _ => x.isSome) <$> request)
  base request stageOneChallenge stageTwoChallenge

/-- Return only the request when the parent supplies the argument later. -/
def spot (stageOneBits stageTwoBits : Nat)
    (commit : Expr (Bits stageOneBits → I prover → Message n))
    (deriveRequest : Expr (Bits stageOneBits → Bits n → Bits stageTwoBits → Option S))
    : Script I (Expr (Option S)) :=
  spotWith stageOneBits stageTwoBits commit deriveRequest fun request _ _ => pure request

end Exchange
