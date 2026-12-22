import security.Definitions.Goals
import security.Definitions.Finite
import security.Properties.Argument
import verity.protocols.accounting.compute.PoUWSpot

/-! PoUW's top layer: the construction `pouwSpot` bound to Exchange, and
    the statements it should satisfy, each an instance of a generic
    property. PoUW's soundness is a resource bound, `Security.Sound` on low
    cost, not knowledge soundness of a relation. Its error terms live here. -/
set_option autoImplicit false
namespace Verity.Properties.PoUW
open Exchange (verifier)

/-- One trial: the random oracle and the verifier's coins (salt, tickets). -/
abbrev Trial (Oracle : Type) := Oracle × Exchange.Fresh

/-- A prover may read the oracle. Preprocessing is whatever it does with
    the oracle before the salt; only `Accounting.cost` prices its work. -/
abbrev Adversary (P V Oracle : Type) := Oracle → Prover P V

/-- The event holds on at most an ε share of the experiment's trials. -/
def rate {Run : Type} (runs : List Run) (ε : Rat) (event : Run → Prop) : Prop :=
  (hits runs event : Rat) ≤ ε * runs.length

/-- A sample of t work-weighted tickets misses an εs share of the registered work. -/
def samplingError (t : Nat) (εs : Rat) : Rat := (1 - εs) ^ t

variable {P V W Tape Oracle : Type}

/-- The construction at one oracle. -/
def protocol (scheme : Oracle → Exchange.PoUWScheme (Two P V)) (H : Oracle) :
    Exchange.Protocol (Two P V) verifier :=
  Exchange.build (Exchange.pouwSpot (scheme H))

/-- PoUW's accounting of a workload family: what an accepted run credits,
    and what a prover spent after the salt. -/
structure Accounting (P V Oracle : Type) where
  scheme : Oracle → Exchange.PoUWScheme (Two P V)
  /-- W: the registered work of the whole workload, ∑ W_ref(u). -/
  registered : V → Rat
  /-- ∑ W_ref(u) over the units the committed trace computes correctly. -/
  credited : Adversary P V Oracle → V → Trial Oracle → Rat
  /-- A sure bound on the prover's cost after the salt, in the cost model. -/
  cost : Adversary P V Oracle → V → Rat
  /-- Two different inputs the run hashed share a SHA-512 digest. -/
  breaks : Adversary P V Oracle → V → Trial Oracle → Prop
  /-- The provers in scope: the workload's domain and the oracle-call bound. -/
  feasible : Adversary P V Oracle → V → Prop

variable (A : Accounting P V Oracle) (runs : V → List (Trial Oracle))

/-- ⟨P,V⟩ = 1 on one trial. -/
def accepted (B : Adversary P V Oracle) (x : V) (r : Trial Oracle) : Prop :=
  let a := protocol A.scheme r.1
  accepts x (run a (B r.1) (honestVerifier a r.2) x)

/-- The honest prover on witness w with tape ρ, at every oracle. -/
def honest (input : Oracle → V → W → Tape → P) (x : V) (w : W) (ρ : Tape) : Adversary P V Oracle :=
  fun H => honestProver (protocol A.scheme H) (input H) x w ρ

/-- **Soundness (exhaustion).** Except within the sampling error and δ, an
    accepted run that breaks nothing cost at least (1 − g)(1 − εs)·W. -/
def Exhausts (g εs : Rat) (t : Nat) (δ : Adversary P V Oracle → V → Rat) : Prop :=
  ∀ B x, A.feasible B x →
    Security.Sound (accepted A B x) (A.breaks B x)
      (fun broke => A.cost B x < (1 - g) * (1 - εs) * A.registered x ∧ ¬broke)
      (rate (runs x) (samplingError t εs + δ B x))

/-- **Completeness.** On a related pair the honest prover is accepted on
    every trial and costs at most W, so W is not under-declared. -/
def Useful (relation : V → W → Prop) (input : Oracle → V → W → Tape → P)
    (trials : V → W → List (Tape × Trial Oracle)) : Prop :=
  ∀ x w, relation x w →
    Security.Useful (fun r => accepted A (honest A input x w r.1) x r.2)
      (fun r => A.cost (honest A input x w r.1) x) (· ≤ A.registered x) (rate (trials x w) 0)

/-- **Privacy.** At every oracle, the transcript reveals nothing about the
    activations beyond the statement and the coins. -/
def Private {Dist : Type → Type} [Monad Dist] (relation : V → W → Prop)
    (input : Oracle → V → W → Tape → P) (tape : Dist Tape)
    (efficient : (V × Exchange.Fresh → Dist Transcript) → Prop)
    (close : Dist Transcript → Dist Transcript → Prop) : Prop :=
  ∀ H, Security.SHVZK relation (fun x w ρ => honestProver (protocol A.scheme H) (input H) x w ρ)
    (honestVerifier (protocol A.scheme H)) (run (protocol A.scheme H)) tape efficient close

/-! The deployed proof's two steps. Both read a credit measure of the
    committed trace, which the layer below extracts from the commitment. -/

/-- **The gap game** at a credit measure: except within δ, a run that
    breaks nothing credits at most its cost / (1 − g). At checked work and
    g₀ this is the named assumption TT(g₀); at `A.credited` it is G_g. -/
def Gap (credit : Adversary P V Oracle → V → Trial Oracle → Rat) (g : Rat)
    (δ : Adversary P V Oracle → V → Rat) : Prop :=
  ∀ B x, A.feasible B x →
    rate (runs x) (δ B x) fun r => A.cost B x < (1 - g) * credit B x r ∧ ¬A.breaks B x r

/-- **Work-weighted sampling.** An accepted run leaves more than an εs
    share of W uncredited within the sampling error. -/
def Sampling (t : Nat) (εs : Rat) : Prop :=
  ∀ B x, Security.Sound (accepted A B x) (A.credited B x)
    (fun c => c < (1 - εs) * A.registered x) (rate (runs x) (samplingError t εs))

/-- Theorem 1: the gap and the sampling give exhaustion; the errors add. -/
def ExhaustsOfGap : Prop :=
  ∀ g εs t δ, g < 1 → Gap A runs A.credited g δ → Sampling A runs t εs → Exhausts A runs g εs t δ

/-- TT(g₀) on checked work gives G_g at g = 1 − (1 − g₀)/Ω when every
    credit is at most Ω times the checked work. -/
def GapOfTT (checked : Adversary P V Oracle → V → Trial Oracle → Rat) (Ω : Rat) : Prop :=
  ∀ g₀ δ, g₀ < 1 → 0 < Ω → (∀ B x r, A.credited B x r ≤ Ω * checked B x r) →
    Gap A runs checked g₀ δ → Gap A runs A.credited (1 - (1 - g₀) / Ω) δ

end Verity.Properties.PoUW
