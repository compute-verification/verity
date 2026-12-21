import security.Definitions.Argument
import verity.protocols.Composition
import verity.runtime.Runtime

/-! Bind the argument properties to a two-party Exchange protocol.
    A prover or verifier is any local algorithm at its endpoint, together
    with its input. The honest ones are the protocol's own projections, so
    Exchange's runtime is the only execution model. -/
set_option autoImplicit false
namespace Verity.Properties
open Exchange (prover verifier roles assign)

/-- The prover's input P holds its witness and randomness. The
    statement is the verifier's input V. -/
abbrev Two (P V : Type) : Exchange.Inputs := roles P V Unit Unit

variable {P V W Tape : Type} (a : Exchange.Protocol (Two P V) verifier)

abbrev Prover (P V : Type) := Exchange.Local (Two P V prover) × P
/-- Only the verifier draws coins. -/
abbrev Verifier (P V : Type) := Exchange.Local (Two P V verifier) × Exchange.Fresh
abbrev Transcript := Option (Exchange.History × Option Bool)

/-- Every packet sent, and the verifier's final verdict. -/
def run (A : Prover P V) (B : Verifier P V) (x : V) : Transcript :=
  (Exchange.interact a.rounds verifier [⟨prover,A.1⟩, ⟨verifier,B.1⟩]
    (fun p _ => assign A.2 x () () p) (fun p => if p = verifier then B.2 else fun _ => none)
    ).toOption.map fun r => (r.sent, r.verdict)

def honestVerifier (c : Exchange.Fresh) : Verifier P V := (a.project verifier, c)

/-- The honest prover assembles its input from the witness and its tape. -/
def honestProver (input : V → W → Tape → P) (x : V) (w : W) (ρ : Tape) : Prover P V :=
  (a.project prover, input x w ρ)

def accepts (_ : V) (t : Transcript) : Prop := ∃ h, t = some (h, some true)

end Verity.Properties

namespace Verity.Properties
open Exchange (prover verifier assign)
variable {P V : Type} (a : Exchange.Protocol (Two P V) verifier)

/-- The honest pair runs exactly the protocol's own simulation. -/
theorem run_honest (valid : a.validate [prover,verifier] = .ok ()) (y : P) (x : V)
    (c : Exchange.Fresh) :
    run a (a.project prover, y) (honestVerifier a c) x =
      ((a.simulate [prover,verifier] (fun p _ => assign y x () () p)
        (fun p => if p = verifier then c else fun _ => none)).toOption.map
        fun r => (r.sent, r.verdict)) := by
  simp [run, honestVerifier, Exchange.Protocol.simulate, valid, bind, Except.bind]

end Verity.Properties
