module

public import security.Definitions.Goals
public import security.Definitions.Finite
public import security.Properties.Computation

/-! Run one graph through its final verifier decision.
    Count every run. In particular, never infer what P did from a verdict. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Inputs Party)

/-- A single sample. The verifier and attesters answer their own requests.
    The candidate prover replies have to replay against P on z and its coins. -/
structure RunInputs (I : Inputs) (n : Nat) where
  z : Program.Input n
  coins : Program.Coins
  input : Nat → Rounds.Provider I Id
  reply : Nat → Option Rounds.Message

/-- Cross the prover's random tapes with those of the other parties.
    Repetitions encode weights. Neither table depends on P or z. -/
structure Experiment (I : Inputs) (Op : Nat → Type) (n : Nat) where
  prover : List Program.Coins
  others : List (Nat → Rounds.Provider I Id)
  nonempty : prover ≠ [] ∧ others ≠ []
  reply : Program Op n → Program.Input n →
    Fin prover.length × Fin others.length → Nat → Option Rounds.Message

variable {I : Inputs} {n : Nat} {Op : Nat → Type}
    (eval : ∀ {k}, Op k → Bits k → Bool)

def Experiment.runs (e : Experiment I Op n) :=
  (List.finRange e.prover.length).flatMap fun i =>
    (List.finRange e.others.length).map (Prod.mk i)

def Experiment.inputs (e : Experiment I Op n) (P : Program Op n) (z : Program.Input n)
    (r : Fin e.prover.length × Fin e.others.length) : RunInputs I n :=
  ⟨z,e.prover.get r.1,e.others.get r.2,e.reply P z r⟩

def RunInputs.answers (t : RunInputs I n) (p : Party) : Rounds.Execution.Answers I :=
  ⟨p,t.input,t.reply⟩

def RunInputs.run (t : RunInputs I n) (p : Party) (g : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit) :=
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
def observe (a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit) (p v : Party)
    (P : Program Op n) (t : RunInputs I n) : Security.Outcome (Option (Computation Op)) :=
  let (out,log) := t.run p a
  let h := Program.replay eval P t.z t.coins (Program.turns p log) (some log.length)
  ⟨decision p v out log, h.map fun h => h.2.assigned⟩

/-- Candidate replies are a way to describe an interaction. A table cannot
    suppress a realizable outcome by supplying an abort or changing a reply. -/
def Experiment.Faithful (e : Experiment I Op n) (a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit) (p v : Party) :=
  ∀ P z r reply,
    let t := e.inputs P z r
    let candidate := observe eval a p v P {t with reply}
    candidate.actual.isSome → observe eval a p v P t = candidate

/-- Require a witness for permission. For soundness, charge even an
    unexplained positive verdict. A failed replay cannot excuse it. -/
def witnessed {A : Type} (p : A → Prop) (value : Option A) :=
  ∃ a, value = some a ∧ p a

def consistent {A : Type} (p : A → Prop) (value : Option A) :=
  ∀ a, value = some a → p a

/-- Missing replay supplies no witness for membership in 𝓔. A positive
    verdict in that case consumes soundness error even when 𝓔 is universal. -/
def AtPeriod {Workload Auditor View : Type} {Dist : Type → Type}
    (a : Rounds.Protocol (Rounds.Local I) (Fin 0) Unit) (p v : Party)
    (e : Experiment I Op n)
    (feasible : Computation Op → Prop) (permitted : Workload → Computation Op → Prop)
    (target prohibited : Computation Op → Prop) (efficientTest : (Computation Op → Bool) → Prop)
    (supported : Workload → Program.Input n → Prop)
    (implements : Workload → Program Op n → Prop) (δ η : Nat)
    (real : Auditor → Program Op n → Program.Input n → Dist View)
    (efficient : Dist View → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  let runs := e.runs
  let run := fun P z r => observe eval a p v P (e.inputs P z r)
  e.Faithful eval a p v ∧
  Security.Secure (consistent feasible) (fun w => witnessed (permitted w))
    (witnessed target) (witnessed prohibited) (fun test => efficientTest (test ∘ some))
    supported run implements (fun event => hits runs event ≤ δ) (fun event => hits runs event ≤ η)
    real efficient close

end Verity.Properties
