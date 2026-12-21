import verity.protocols.Declaration
import verity.protocols.proof.SPOT

namespace Exchange
open Verity (Bits Message)

/-- Registration fixes values at setup. Each period publishes one declaration.
    The parent shares it with SPOT, compute accounting and network accounting.
    The memory attester can run independently. -/
def period {I : Inputs} {S : Type} {declarationBits stageOneBits commitmentBits stageTwoBits : Nat}
    (declare : I prover → Message declarationBits)
    (verifyDeclaration : Bits declarationBits → I verifier → Bool)
    (commit : Bits declarationBits → Bits stageOneBits → I prover → Message commitmentBits)
    (deriveRequest : Bits declarationBits → Bits stageOneBits → Bits commitmentBits →
      Bits stageTwoBits → Option S)
    (prove : Expr (Option S) → Script I Unit)
    (computeAccounting networkAccounting : Expr (Bits declarationBits) → Script I Unit)
    (memoryAccounting : Script I Unit) : Script I Unit := do
  let declared ← declaration declare verifyDeclaration
  let proof : Script I Unit := do
    let request ← spot stageOneBits stageTwoBits (commit <$> declared) (deriveRequest <$> declared)
    prove request
  parallel proof (parallel (computeAccounting declared)
    (parallel (networkAccounting declared) memoryAccounting))

end Exchange
