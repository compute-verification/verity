import verity.protocols.proof.Recursion

set_option autoImplicit false
namespace Rounds.Examples
open Verity in
/-- Test argument only. Publish each opening, then evaluate the relation. -/
def discloseGraph {I : Inputs} (p v : Party) : Graph.Outer I := fun s w check =>
  let reveal := fun (_ : Fin w) =>
    Dataflow.apply (Op := Action I) (W := WireFn) (n := s+1)
      ⟨p,.none,fun _ xs => xs.getLast?⟩ (id : Fin (s+1) → Fin (s+1)) (.ret (O := Unit) Sum.inr)
  let send := (Dataflow.mapIndexed reveal).rewire fun z : Fin w × Fin (s+1) =>
    Fin.lastCases (Sum.inr z.1) Sum.inl z.2
  send.plug <| .apply (n := s+w) (.test v fun xs => check (xs.take s) (xs.drop s))
    (Fin.addCases (fun i => .inl (.inl i)) (fun i => .inr (i,()))) (.ret Sum.inr)

end Rounds.Examples
