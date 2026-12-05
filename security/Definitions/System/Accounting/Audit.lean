module

public import Definitions.Certifier.Bridge
public import Definitions.Compose.Joint
public import Definitions.Model.Computation
public import Definitions.Model.Argument

/-!
# An audited run (trusted)

What PoUS's guarantee is about; PoUW's, PoUB's and the wipe's are each in a game of its own. The compute, bandwidth
and capacity audits run together on one device (`ResourceAccounting.Run`), each with coins of its own, and charge
accounts of the device model. An audited run is that joint audit with what the machines did at each value of the
coins: the audit's schedule is the one the run induces on the device, so what an audit says of an account's charge
it says of the gates charged to that account, and those gates are the declared circuit's (`Audited.computation`).

Each audit is a narrowing on the audits' coins (`Audited.narrowing`): its verdict, a set of computations at each
value of the coins, and its error. The run its guarantee is stated at is the coins alone (`Audited.interaction`):
the developer is the audited run, fixed before the coins, and sends no message in it.

Over a run with messages (`Verity.Interaction`) the audit is a narrowing on the verifier's output, its verdict the
verifier's, and `AuditOver` takes the one guarantee to the other: for each program, the run against it is an
audited run, which accepts wherever the verifier does.
-/

@[expose] public section

namespace Slowdown.Security

open Verity ResourceAccounting Finset

/-- **An audited run** on the device `d`: the joint audit `audit`, and at each value `ω` of the audits' coins the run
of everything the machines did (`run ω`) with its usage and registered inputs, the account each gate is charged to
(`acct ω`) and its op class (`cls ω`). The device is the leaves `chip ∪ mem`, with memory link `hbm` and side
channels `side`, and the audit's schedule is the one the run induces on it (`induced`). -/
structure Audited (L : Type*) (E : Type) {ι : Type} (d : Device ι) (α : Type) [Fintype α] (ΩW ΩQ ΩS : Type) where
  audit : Run d α ΩW ΩQ ΩS
  run : ΩW × ΩQ × ΩS → Actual.Run L
  usage : ∀ ω, Usage (run ω).A E
  registered : ∀ ω, Finset (Fin (run ω).A.N)
  registered_input : ∀ ω, ∀ a ∈ registered ω, (run ω).A.isInput a = true
  acct : ∀ ω, Fin (run ω).A.N → α
  cls : ∀ ω, Fin (run ω).A.N → Option OpClass
  chip : Finset L
  mem : Finset L
  hbm : E × L
  side : ι → E × L
  induced : ∀ ω, audit.schedule ω = (run ω).schedule chip mem (cls ω) (acct ω) (usage ω).link hbm side

namespace Audited

open scoped ENNReal

variable {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] {d : Device ι}
  (au : Audited L E d α ΩW ΩQ ΩS)

/-- **The computation at the coins `ω`**: the run with its usage and registered inputs, its declared circuit's gates
those charged to the account of the resource `res`. -/
abbrev computation (res : Resource) (ω : ΩW × ΩQ × ΩS) : Computation L E :=
  ⟨au.run ω, au.usage ω, au.registered ω, au.registered_input ω, univ.filter fun g => au.acct ω g = au.audit.acct res⟩

/-- **The audit of the resource `res` as a subprotocol**, enforcing the computations `D ω` at the coins `ω` with
error `ε`. -/
def narrowing (res : Resource) (D : ΩW × ΩQ × ΩS → Set (Computation L E)) (ε : ℝ) :
    Narrowing (ΩW × ΩQ × ΩS) (Computation L E) :=
  ⟨au.audit.accepts res, D, ENNReal.ofReal ε⟩

/-- **The run of the audits' coins**, the developer's circuit at each value of them the computation whose declared
circuit's gates are those charged to the account of `res`. -/
abbrev interaction [Fintype ΩW] [Fintype ΩQ] [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩQ] [Nonempty ΩS] (res : Resource) :
    Interaction (ΩW × ΩQ × ΩS) (Computation L E) :=
  .coins (ΩW × ΩQ × ΩS) (au.computation res)

end Audited

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

/-- **An audit's guarantee at each program's audited run is its guarantee over the run.** `p` is the audit as the
verifier has it: a verdict and a set read off the verifier's output. Where for every program `P` there is an
audited run `au` whose coins are the run's against `P` (`Interaction.AtCoins`), whose computation at the coins is
`P`'s circuit, its declared circuit's gates those charged to the account of `res`, and at which the audit of `aud`
enforces `D` with error `ε`, accepting wherever the verifier's verdict does, with `D` within `p`'s set and `ε` at
most its error, `p` enforces its set in the run. -/
def AuditOver : Prop :=
  ∀ {L : Type*} {E α₀ : Type} (I : Interaction.{_, v} α₀ (Computation L E)) (p : Narrowing α₀ (Computation L E))
    (aud : Resource),
    (∀ P, ∃ (ι α ΩW ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
        (_ : Fintype ΩS) (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι)
        (au : Audited L E d α ΩW ΩQ ΩS) (out : ΩW × ΩQ × ΩS → α₀) (res : Resource)
        (D : ΩW × ΩQ × ΩS → Set (Computation L E)) (ε : ℝ),
        I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
          (∀ ω, p.verdict (out ω) → au.audit.accepts aud ω) ∧ (∀ ω, D ω ⊆ p.enforced (out ω)) ∧
          ENNReal.ofReal ε ≤ p.error ∧ (au.narrowing aud D ε).Enforces (au.interaction res)) →
      p.Enforces I

end Slowdown.Guarantees
