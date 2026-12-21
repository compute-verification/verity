import security.Definitions.Argument
import verity.protocols.Composition
import verity.runtime.Runtime

/-! Bind the argument properties to a two-party Exchange protocol.
    A prover or verifier is any local algorithm at its endpoint, together
    with its input. The honest ones are the protocol's own projections, so
    Exchange's runtime is the only execution model. A schedule that Core
    rejects has no transcript, and every transcript is what the verifier
    observed: no prover-private message reaches an extractor or simulator. -/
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
/-- The verifier's local record: what it sent and received, its faults
    and its decisions. -/
abbrev Transcript := Option Exchange.State

/-- Validate the schedule, run both endpoints, and keep the verifier's record. -/
def run (A : Prover P V) (B : Verifier P V) (x : V) : Transcript :=
  let result : Except String Exchange.Run := do
    a.validate [prover,verifier]
    Exchange.interact a.rounds verifier [⟨prover,A.1⟩, ⟨verifier,B.1⟩]
      (fun p _ => assign A.2 x () () p) (fun p => if p = verifier then B.2 else fun _ => none)
  result.toOption.map fun r => r.localState verifier

def honestVerifier (c : Exchange.Fresh) : Verifier P V := (a.project verifier, c)

/-- The honest prover assembles its input from the witness and its tape. -/
def honestProver (input : V → W → Tape → P) (x : V) (w : W) (ρ : Tape) : Prover P V :=
  (a.project prover, input x w ρ)

def accepts (_ : V) (t : Transcript) : Prop := ∃ s, t = some s ∧ s.verdict = some true

/-- The honest pair runs exactly the protocol's own simulation. -/
theorem run_honest (y : P) (x : V) (c : Exchange.Fresh) :
    run a (a.project prover, y) (honestVerifier a c) x =
      ((a.simulate [prover,verifier] (fun p _ => assign y x () () p)
        (fun p => if p = verifier then c else fun _ => none)).toOption.map
        fun r => r.localState verifier) := by
  simp [run, honestVerifier, Exchange.Protocol.simulate]

end Verity.Properties
