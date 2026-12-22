import security.Definitions.Goals
import security.Definitions.Finite
import security.Properties.Interaction
import verity.protocols.accounting.compute.PoUW

/-! PoUW's top layer over Core's rounds. The construction is Core's `pouw`
    behind the registered workload, at each random oracle. A prover is a
    program of a cost model fixed before it, so its cost, its oracle calls
    and the inputs it hashed come from the model, not from the statement.
    Exhaustion is `Security.Sound` under a budget, not knowledge soundness
    of a relation. The construction's error terms live here. -/
set_option autoImplicit false
namespace Verity.Properties.PoUW
open Rounds

/-- What a program uses on one trial, as its model reports: its cost
    after the salt, its oracle calls and the inputs it hashed. -/
structure Usage (Q : Type) where
  cost : Rat
  calls : Nat
  hashed : List Q

/-- One trial: the random oracle, the honest prover's tape and the
    verifier's coins. -/
abbrev Trial (Q R Tape Coins : Type) := (Q → R) × Tape × Coins

/-- PoUW's cost models. -/
abbrev Model (Q R Tape Coins : Type) := Rounds.Model (Q → R) (Trial Q R Tape Coins) (Usage Q)

/-- One audit of a workload family. The verifier fixes the registered
    workload at index zero. Core's `pouw` then issues the salt, receives
    the trace commitment, samples work-weighted tickets and checks the
    opening. The prover's functions and the check may read the oracle. -/
structure Audit (I : Inputs) (Q R Tape Coins Workload X : Type) where
  prover : Party
  verifier : Party
  witness : I prover X
  salt : I verifier Message
  sample : I verifier Message
  workload : Workload → Message
  form : (Q → R) → X → Message → Option Message
  opening : (Q → R) → X → Message → Message → Option Message
  check : (Q → R) → List Message → Bool
  /-- W: the registered work of the whole workload, ∑ W_ref(u). -/
  registered : Workload → Rat
  /-- Each workload's trials and the answers they give. -/
  experiment : Workload → Experiment I (Trial Q R Tape Coins)

variable {I : Inputs} {Q R Tape Coins Workload X : Type}
  (a : Audit I Q R Tape Coins Workload X) (M : Model Q R Tape Coins)

def Audit.protocol (H : Q → R) (x : Workload) : Protocol I :=
  ⟨a.verifier, [], .none, fun _ _ => some (a.workload x), false⟩ ::
    pouw a.prover a.verifier a.witness a.salt a.sample (a.form H) (a.opening H) (a.check H)

/-- Core accepts the audit's schedule at every oracle and workload. -/
theorem Audit.protocol_valid (H : Q → R) (x : Workload) : (a.protocol H x).valid = true := rfl

/-- PoUW has no attester, so nothing it asks for is measured. -/
abbrev Audit.measurement : Measurement I a.prover a.verifier (Trial Q R Tape Coins) (Usage Q) := .none

/-- ⟨P,V⟩ = 1 when the program plays the prover on one trial. -/
def accepted (prog : M.Program) (x : Workload) (t : Trial Q R Tape Coins) : Prop :=
  M.Accepted (a.experiment x) a.measurement Prod.fst (a.protocol · x) prog t

/-- The run breaks SHA-512: two different inputs it hashed share a digest. -/
def breaks (prog : M.Program) (t : Trial Q R Tape Coins) : Prop :=
  ∃ u ∈ (M.usage prog t).hashed, ∃ v ∈ (M.usage prog t).hashed, u ≠ v ∧ t.1 u = t.1 v

/-- On every trial the program costs at most T after the salt and makes
    at most q oracle calls. -/
def Bounded (prog : M.Program) (T : Rat) (q : Nat) : Prop :=
  ∀ t, (M.usage prog t).cost ≤ T ∧ (M.usage prog t).calls ≤ q

/-- The chance that t work-weighted tickets all miss an εs share of W. -/
def samplingError (t : Nat) (εs : Rat) : Rat := (1 - εs) ^ t

/-- **Soundness (exhaustion).** A program whose budget is below
    (1 − g)(1 − εs)·W is accepted without breaking SHA-512 within ε. -/
def Exhausts (g εs : Rat) (ε : Workload → Nat → Rat) : Prop :=
  ∀ x prog T q, Bounded M prog T q → T < (1 - g) * (1 - εs) * a.registered x →
    Security.Sound (accepted a M prog x) (breaks M prog) Not ((a.experiment x).atMost (ε x q))

/-- **Completeness.** One program per workload implements the prover's
    rounds, stays within W and its reference calls, and is accepted on
    every trial. -/
def Useful (honest : Workload → M.Program) (calls : Workload → Nat) : Prop :=
  ∀ x, Bounded M (honest x) (a.registered x) (calls x) ∧
    M.Implements (a.experiment x) a.measurement Prod.fst (a.protocol · x) (honest x) ∧
    Security.Useful (accepted a M (honest x) x) (fun t => (M.usage (honest x) t).cost)
      (· ≤ a.registered x) ((a.experiment x).atMost 0)

/-- The oracle together with the verifier's view. -/
abbrev Seen (Q R : Type) := (Q → R) × Option (List (Option Message))

/-- **Privacy: SHVZK in the random-oracle model.** Given the workload and
    the verifier's coins, one simulator reproduces the oracle together with
    the verifier's view, so it may program the oracle. The real oracle and
    the prover's tape are drawn independently. -/
def Private {Dist : Type → Type} [Monad Dist] (oracle : Dist (Q → R)) (tape : Dist Tape)
    (efficient : (Workload × Coins → Dist (Seen Q R)) → Prop)
    (close : Dist (Seen Q R) → Dist (Seen Q R) → Prop) : Prop :=
  Security.Private (Auditor := Unit)
    (fun _ (xc : Workload × Coins) => do
      let H ← oracle
      let ρ ← tape
      let g := a.protocol H xc.1
      pure (H, (g.trial ((a.experiment xc.1).answer (H,ρ,xc.2))).map (g.view a.verifier)))
    (fun _ xc => pure xc) efficient close

/-! The deployed proof's two steps. Both read `credit`: ∑ W_ref over the
    units that the committed trace computes correctly. The layer below
    extracts the committed trace from the oracle queries. -/

/-- **Work-weighted sampling.** A run that is accepted and breaks nothing
    credits at least (1 − εs)·W, except within the sampling error and the
    error εopen of checking the opened units. -/
def Sampling (credit : M.Program → Workload → Trial Q R Tape Coins → Rat)
    (t : Nat) (εs εopen : Rat) : Prop :=
  ∀ x prog, (a.experiment x).atMost (samplingError t εs + εopen) fun r =>
    accepted a M prog x r ∧ credit prog x r < (1 - εs) * a.registered x ∧ ¬breaks M prog r

/-- **The gap game** at a credit measure. A program with budget T credits
    more than T / (1 − g) without breaking SHA-512 only within δ. At the
    checked work and g₀ this is the named assumption TT(g₀). -/
def Gap (credit : M.Program → Workload → Trial Q R Tape Coins → Rat)
    (g : Rat) (δ : Workload → Nat → Rat) : Prop :=
  ∀ x prog T q, Bounded M prog T q →
    (a.experiment x).atMost (δ x q) fun r => T < (1 - g) * credit prog x r ∧ ¬breaks M prog r

end Verity.Properties.PoUW
