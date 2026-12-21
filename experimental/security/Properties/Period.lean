import security.Definitions.Goals
import security.Definitions.Finite
import security.Properties.Computation

/-! Fix a composed script and the zero-based index of a verifier decision.
    Count every run. In particular, never infer what P did from a verdict. -/
set_option autoImplicit false
namespace Verity.Properties
open Exchange (Inputs Party verifier Script)

abbrev Computation (Op : Nat → Type) := (C : CircuitDescription Op) × C.Trace

/-- The experiment supplies inputs, verifier and attester randomness, and
    candidate prover packets. Replay checks the latter against P. -/
structure RunInputs (I : Inputs) (n : Nat) where
  initial : Fin n → Program.Initial × Bool
  fresh : Nat → List Program.Fresh
  input : ∀ p, Nat → I p
  coins : Party → Exchange.Fresh
  reply : Exchange.Fresh

structure Observation (Op : Nat → Type) where
  verdict : Option Bool := none
  actual : Option (Computation Op) := none

variable {I : Inputs} {n : Nat} {Op : Nat → Type}
    (eval : ∀ {k}, Op k → Bits k → Bool)

/-- Run the actual verifier and attesters. Use the selected decision's
    boundary even if a later decision is incomplete. -/
def observe (a : Exchange.Protocol I verifier) (names : List Party) (i : Nat)
    (P : Program Op n) (t : RunInputs I n) : Observation Op := Id.run do
  let .ok () := a.validate names | return {}
  let .ok r := (Program.withReplies a t.reply).simulate names t.input t.coins | return {}
  let some (cut,b) := (r.localState verifier).decisions[i]? | return {}
  let history := Program.replay eval P t.initial t.fresh a r.sent (some cut)
  return ⟨b, history.map fun h =>
    ⟨h.2.circuit, h.2.circuit.evaluate eval h.2.inputs⟩⟩

/-- Require a witness for permission. For soundness, charge even an
    unexplained positive verdict. A failed replay cannot excuse it. -/
def witnessed {A : Type} (p : A → Prop) (value : Option A) :=
  ∃ a, value = some a ∧ p a

def consistent {A : Type} (p : A → Prop) (value : Option A) :=
  ∀ a, value = some a → p a

/-- Security at decision i of one compiled composition. This is a
    per-decision statement. The finite experiment specifies the weights. -/
def AtPeriod {Workload Input Seed Auditor Info View : Type} {Dist : Type → Type} [Bind Dist]
    (body : Script I Unit) (names : List Party) (i : Nat)
    (runs : List Seed) (inputs : Program Op n → Input → Seed → RunInputs I n)
    (feasible : Computation Op → Prop) (permitted : Workload → Computation Op → Prop)
    (prohibited : Computation Op → Prop) (valid : Workload → Input → Prop)
    (implements : Workload → Program Op n → Prop) (δ η : Nat)
    (real : (Workload → Program Op n) → Auditor → ((w : Workload) × {x // valid w x}) → Dist View)
    (disclose : (Workload → Program Op n) → Auditor → ((w : Workload) × {x // valid w x}) → Dist Info)
    (efficient : (Info → Dist View) → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  let run := fun P x r => observe eval (Exchange.build body) names i P (inputs P x r)
  Security.Secure (consistent feasible) (fun w => witnessed (permitted w)) (consistent prohibited)
    valid (fun P x r => (run P x r).verdict = some true) (fun P x r => (run P x r).actual)
    implements (fun e => hits runs e ≤ δ) (fun e => hits runs e ≤ η)
    real disclose efficient close

end Verity.Properties
