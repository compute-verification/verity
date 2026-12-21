import verity.protocols.accounting.Attestation

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {a b : Nat}

/-- The verifier receives one bit. Queries, replies and timing stay local. -/
def pous (count : Nat) (query : Fin count → Expr (I memory → Option (Bits a)))
    (reply : Bits a → I prover → Message b)
    (test : Fin count → Expr (Bits a → Bits b → I memory → Bool)) : Script I Unit := do
  let mut ok : Expr (I memory → Bool) := pure fun _ => count > 0
  for i in List.finRange count do
    let q ← message? memory [prover] (query i)
    let r ← message prover [memory] (reply <$> q)
    ok := (fun f g x => f x && g x) <$> ok <*> (test i <*> q <*> r)
  certifyMemory ok

end Exchange
