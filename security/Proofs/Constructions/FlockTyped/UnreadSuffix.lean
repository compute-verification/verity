module
public import Proofs.Constructions.FlockTyped.RecoverMessages

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

/-- A fixed auditor reads one bit and stops. The message interface
records both bits. Even an unbounded decoder cannot recover those
messages from this auditor's delivered log alone. -/
theorem unread_suffix :
    let ts : List Move := [.send]
    let p := fun b : Bool => serve (fun _ _ => some [false,b]) ts 0 [[]]
    let q : Endpoint Party Bool Unit := .recv prover fun _ => .done ()
    ¬ ∃ decode : List (Party × Bool) → List (Party × Message), ∀ b,
      decode (connect prover verifier (sendFrames (p b) []) q).1 =
        (connect prover verifier (p b) (messageAuditor ts q)).1 := by
  rintro ts p q ⟨decode,works⟩
  have left : decode [(prover,false)] = [(prover,[false,false])] := works false
  have right : decode [(prover,false)] = [(prover,[false,true])] := works true
  cases left.symm.trans right

end Constructions.FlockTyped.Phase
