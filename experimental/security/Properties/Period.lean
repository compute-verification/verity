import security.Definitions.Goals
import security.Definitions.Finite
import security.Properties.Computation

/-! Fix the final schedule and the zero-based index of a verifier decision.
    Count every run. In particular, never infer what P did from a verdict. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Inputs Party)

abbrev Computation (Op : Nat → Type) := (C : CircuitDescription Op) × C.Trace

/-- The experiment supplies inputs, verifier and attester randomness, and
    candidate prover packets. Replay checks the latter against P. -/
structure RunInputs (I : Inputs) (n : Nat) where
  initial : Fin n → Program.Initial × Bool
  fresh : Nat → List Program.Fresh
  input : Nat → Rounds.Provider I Id
  reply : Nat → Option Rounds.Message

structure Observation (Op : Nat → Type) where
  verdict : Option Bool := none
  actual : Option (Computation Op) := none

variable {I : Inputs} {n : Nat} {Op : Nat → Type}
    (eval : ∀ {k}, Op k → Bits k → Bool)

/-- Only a labelled verifier result can be a decision. -/
def decision (a : Rounds.Protocol I) (p v : Party) (i : Nat) : Option Nat := do
  guard (p != v)
  let j ← a.outputs[i]?
  guard (a[j]?.map Rounds.Round.party == some v)
  return j

def bit : Option Rounds.Message → Option Bool
  | some [b] => some b
  | _ => none

/-- Interpret the designated output of the actual run. Even a positive
    verdict without a matching program remains in the experiment. -/
def observe (a : Rounds.Protocol I) (p v : Party) (i : Nat)
    (P : Program Op n) (t : RunInputs I n) : Observation Op := Id.run do
  let some j := decision a p v i | return {}
  let .ok m := Program.play a p t.input t.reply | return {}
  let h := Program.replay eval P t.initial t.fresh a p m (some (j+1))
  return ⟨bit (m[j]?.join), h.map fun h =>
    ⟨h.2.circuit, h.2.circuit.evaluate eval h.2.inputs⟩⟩

/-- Require a witness for permission. For soundness, charge even an
    unexplained positive verdict. A failed replay cannot excuse it. -/
def witnessed {A : Type} (p : A → Prop) (value : Option A) :=
  ∃ a, value = some a ∧ p a

def consistent {A : Type} (p : A → Prop) (value : Option A) :=
  ∀ a, value = some a → p a

/-- Missing replay supplies no witness for membership in 𝓔. A positive
    verdict in that case consumes soundness error even when 𝓔 is universal. -/
def AtPeriod {Workload Public Input Seed Auditor View : Type} {Dist : Type → Type}
    (a : Rounds.Protocol I) (p v : Party) (i : Nat)
    (runs : List Seed) (inputs : Program Op n → Public × Input → Seed → RunInputs I n)
    (feasible : Computation Op → Prop) (permitted : Workload → Computation Op → Prop)
    (target prohibited : Computation Op → Prop) (efficientTest : (Computation Op → Bool) → Prop)
    (supported : Workload → Public × Input → Prop)
    (implements : Workload → Program Op n → Prop) (δ η : Nat)
    (real : Auditor → Program Op n → Public × Input → Dist View)
    (efficient : (Public → Dist View) → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  let run := fun P x r => observe eval a p v i P (inputs P x r)
  Security.Secure (consistent feasible) (fun w => witnessed (permitted w))
    (witnessed target) (witnessed prohibited) (fun test => efficientTest (test ∘ some))
    supported (fun P x r => (run P x r).verdict = some true) (fun P x r => (run P x r).actual)
    implements (fun event => hits runs event ≤ δ) (fun event => hits runs event ≤ η)
    real efficient close

end Verity.Properties
