import verity.protocols.accounting.Attestation

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n a b c : Nat}

/-- The prover commits after the seed and before the memory attester selects the opening. -/
def poub (seed : Expr (I memory → Bits n))
    (commit : Bits n → I prover → Message a)
    (query : Bits n → Bits a → I memory → Bits b)
    (reveal : Bits n → Bits b → I prover → Message c)
    (test : Bits n → Bits a → Bits b → Bits c → I memory → Bool) : Script I Unit := do
  let s ← message memory [prover] ((fun f x => Thunk.pure (f x)) <$> seed)
  let root ← message prover [memory] (commit <$> s)
  let q ← message memory [prover] ((fun a b x => Thunk.pure (query a b x)) <$> s <*> root)
  let r ← message prover [memory] (reveal <$> s <*> q)
  certifyMemory (test <$> s <*> root <*> q <*> r)

end Exchange
