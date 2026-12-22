import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {v : Party} {n : Nat} {S : Type}

/-- The parent fixes the inputs and outputs of the stage-one blocks.
    The prover then commits to the remaining inputs and outputs of the
    stage-two blocks inside the first sample. Give the base argument
    the verifier's request and both challenges separately so a prover
    can select its witness without reading the verifier's data. -/
def spotWith {α : Type} (p : Party) (stageOneBits stageTwoBits : Nat)
    (commit : Expr (Bits stageOneBits → I p → Message n))
    (deriveRequest : Expr (Bits stageOneBits → Bits n → Bits stageTwoBits → Option S))
    (base : Expr (Option S) → Expr (Bits stageOneBits) → Expr (Bits stageTwoBits) → Build I v α)
    : Build I v α := do
  let stageOneChallenge ← challenge v [p] stageOneBits
  let commitment ← message p [v] (commit <*> stageOneChallenge)
  let stageTwoChallenge ← challenge v [p] stageTwoBits
  let request := deriveRequest <*> stageOneChallenge <*> commitment <*> stageTwoChallenge
  check ((fun x _ => x.isSome) <$> request)
  base request stageOneChallenge stageTwoChallenge

/-- Return only the request when the parent supplies the argument later. -/
def spot (p : Party) (stageOneBits stageTwoBits : Nat)
    (commit : Expr (Bits stageOneBits → I p → Message n))
    (deriveRequest : Expr (Bits stageOneBits → Bits n → Bits stageTwoBits → Option S))
    : Build I v (Expr (Option S)) :=
  spotWith p stageOneBits stageTwoBits commit deriveRequest fun request _ _ => pure request

end Exchange
