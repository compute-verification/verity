import security.Definitions.Goals
import security.Definitions.Finite
import security.Properties.Computation

/-! Run one graph through its final verifier decision.
    Count every run. In particular, never infer what P did from a verdict. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Inputs Party)

/-- Representation of the realized computation ρ for one period.
    C records the gates and ordered output references, τ their values. -/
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

def RunInputs.answers (t : RunInputs I n) (p : Party) : Rounds.Execution.Answers I :=
  ⟨p,t.input,t.reply⟩

def RunInputs.run (t : RunInputs I n) (p : Party) (g : Rounds.Graph I 0) :=
  (Rounds.Execution.play (t.answers p) g Fin.elim0).run []

def bit : Option Rounds.Message → Option Bool
  | some [b] => some b
  | _ => none

/-- A decision requires the verifier's last action to agree with the
    single graph output. A missing dependency or malformed bit cannot pass. -/
def decision (p v : Party) (out : Unit → Option Rounds.Message) (log : Rounds.Log) :
    Option Bool := do
  let some (.turn _ q (some _) y) := log.getLast? | none
  guard (p ≠ v ∧ q = v ∧ y = out ())
  bit y

/-- Count every run. Program replay cannot change the verdict. -/
def observe (a : Rounds.Graph I 0) (p v : Party)
    (P : Program Op n) (t : RunInputs I n) : Observation Op :=
  let (out,log) := t.run p a
  let h := Program.replay eval P t.initial t.fresh (Program.turns p log) (some log.length)
  ⟨decision p v out log, h.map fun h =>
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
    (a : Rounds.Graph I 0) (p v : Party)
    (runs : List Seed) (inputs : Program Op n → Public × Input → Seed → RunInputs I n)
    (feasible : Computation Op → Prop) (permitted : Workload → Computation Op → Prop)
    (target prohibited : Computation Op → Prop) (efficientTest : (Computation Op → Bool) → Prop)
    (supported : Workload → Public × Input → Prop)
    (implements : Workload → Program Op n → Prop) (δ η : Nat)
    (real : Auditor → Program Op n → Public × Input → Dist View)
    (efficient : (Public → Dist View) → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  let run := fun P x r => observe eval a p v P (inputs P x r)
  Security.Secure (consistent feasible) (fun w => witnessed (permitted w))
    (witnessed target) (witnessed prohibited) (fun test => efficientTest (test ∘ some))
    supported (fun P x r => (run P x r).verdict = some true) (fun P x r => (run P x r).actual)
    implements (fun event => hits runs event ≤ δ) (fun event => hits runs event ≤ η)
    real efficient close

end Verity.Properties
