module

public import verity.protocols.proof.Recursion

@[expose] public section

set_option autoImplicit false
namespace Rounds.Examples
open Verity in
/-- Test argument only. Publish each opening, then evaluate the relation. -/
def discloseGraph {I : Inputs} (p v : Party) : Protocol.Outer I := fun s w check =>
  let reveal : Protocol (Local I) (Fin (s+1)) Unit := .atom (.action (.atParty p .none (fun _ xs => xs.getLast?)))
  let send := (reveal.map w).rewire fun z : Fin w × Fin (s+1) =>
    Fin.lastCases (Sum.inr z.1) Sum.inl z.2
  let verify : Protocol (Local I) (Fin (s+w)) Unit := .atom (.action (.test v fun xs => check (xs.take s) (xs.drop s)))
  (verify.rewire (Fin.addCases (Sum.inl ∘ Sum.inl) (fun j => .inr (j,())))).comp send.withInput

end Rounds.Examples
