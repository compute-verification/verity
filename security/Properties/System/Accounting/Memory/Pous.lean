module

public import Definitions.System.Accounting.Memory.Pous
public import Properties.Pous.PeriodGame

/-!
# PoUS at its deployed check: the bits a server holds

`Definitions.System.Accounting.Memory.Pous` states what the capacity audit enforces where it has its per-run
guarantee (`CapacityAudited`, `RegisteredAudited`). Here the audit is PoUS's period, whose guarantee is stated over
the verifier's code (`Pous.Period.PeriodCapacity`), so the run-level statements take no guarantee of the audit's.

* `Pous.Period.Realizes`: a joint run's capacity audit is PoUS's period, the run's device running a strategy under
  the device model and the instantiation, at a certificate that fits the state bound, its verdict the verifier's
  whole decision outside a break. No guarantee of the audit's is part of it.
* `PousAudited`, `PousRegisteredAudited`: the run is PoUS's audit of the machines at a window, `CapacityAudited` and
  `RegisteredAudited` with the realization in place of the per-run guarantee.
* `PousHeldRun`, `PousRegisteredRun`: under P2's security in the ring model, PoUS enforces the bits held, and the
  registered inputs held, with error `δ + ε_max`, in the run.
* `PousRegisteredHeldAudited` is `RegisteredHeldAudited` at PoUS: at a cut a tick of the run comes before, the
  realization; at tick 0, the premise that the audit enforces the registered inputs held.
-/

@[expose] public section

set_option exponentiation.threshold 20000

namespace Pous.Period

open Pous.EndToEnd PousVerifier PousVerifier.Properties

/-- **Run `r`'s capacity audit is PoUS's period**, at the budget `(D, K, R)` and the certificate `S`. Its capacity
coins are the ring game's. The device runs a prover strategy under the device model (`DeviceModel`) and the
instantiation (`Instantiates`), the certificate fits the state bound `S₀` (`Fits`), and the capacity audit accepts
only where the verifier's whole decision accepts the period with no break in its data. -/
def Realizes {ι α ΩW ΩQ : Type} [Fintype ι] [Fintype α] {d : ResourceAccounting.Device ι} (D K R : ℕ) (S : ℝ)
    (r : ResourceAccounting.Run d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)) : Prop :=
  ∃ (P : Audits ΩW ΩQ) (τ : Strategy ΩW ΩQ) (round : ℕ),
    DeviceModel r P τ D K R round ∧ Instantiates P τ ∧
      Fits d (r.win .capacity).len round S Pous.EndToEnd.S ∧
      ∀ ω, r.accepts .capacity ω → P.Accepts ω ∧ ¬ P.Break ω

end Pous.Period

namespace Slowdown.Security

open Verity ResourceAccounting Pous Pous.EndToEnd PousVerifier PousVerifier.Properties

universe v

variable {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **The run is PoUS's audit of the machines at window `(i, j)`**, at the budget `(D, K, R)`. As `CapacityAudited`
with the capacity coins the ring game's and, in place of the capacity audit's per-run guarantee, the audited run's
capacity audit PoUS's period at the certificate (`Pous.Period.Realizes`). -/
def PousAudited (D K R : ℕ) (verdict : α₀ → Prop) (amount : α₀ → ℕ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ : Type) (_ : Fintype ι) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
      (out : ΩW × ΩQ × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) → α₀) (res : Resource)
      (c : ℕ) (S : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .capacity ω) ∧ (∀ ω, amount (out ω) ≤ ⌈S⌉₊) ∧
      au.audit.acct res = au.audit.acct .capacity ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .capacity = ⟨c, 1⟩ ∧ F.cuts.τ j.castSucc = c + 1 ∧ Pous.Period.Realizes D K R S au.audit

/-- **The run's registered inputs are PoUS's audit of the machines at window `(i, j)`**, at the budget `(D, K, R)`.
As `RegisteredAudited` with the capacity coins the ring game's and, in place of the capacity audit's per-run
guarantee, the audited run's capacity audit PoUS's period at the certificate (`Pous.Period.Realizes`). -/
def PousRegisteredAudited (D K R : ℕ) (verdict : α₀ → Prop) (amount : α₀ → ℕ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ : Type) (_ : Fintype ι) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
      (out : ΩW × ΩQ × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) → α₀) (res : Resource)
      (c : ℕ) (S : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .capacity ω) ∧ (∀ ω, amount (out ω) ≤ ⌈S⌉₊) ∧
      (∀ ω g, au.acct ω g = au.audit.acct .capacity → g ∈ au.registered ω) ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .capacity = ⟨c, 1⟩ ∧ F.cuts.τ j.castSucc = c + 1 ∧ Pous.Period.Realizes D K R S au.audit

/-- **The registered inputs held are PoUS's audit at the cut that opens window `(i, j)`.** `RegisteredHeldAudited`
at PoUS: where a tick of the run comes before the cut, the run's registered inputs are PoUS's audit of the machines
there (`PousRegisteredAudited`); at a cut at tick 0, that the audit enforces the registered inputs held, with
PoUS's error, is the premise. -/
def PousRegisteredHeldAudited (D K R : ℕ) (verdict : α₀ → Prop) (amount : α₀ → ℕ) : Prop :=
  (0 < F.cuts.τ j.castSucc → PousRegisteredAudited I F i j D K R verdict amount) ∧
    (F.cuts.τ j.castSucc = 0 →
      (registeredHeld F i j verdict amount (ENNReal.ofReal ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal))).Enforces I)

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security Pous.EndToEnd

universe v

/-- **PoUS enforces the bits held, over a run.** Under P2's security in the ring model at `(D, K, R)`
(`P2RingAuditSecure`), where the run is PoUS's audit of the machines at window `(i, j)` (`PousAudited`), the audit
enforces `HeldAtLeast` at the amount the verifier reads, with PoUS's error `δ + ε_max`, in the run. -/
def PousHeldRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (D K R : ℕ) (verdict : α₀ → Prop) (amount : α₀ → ℕ),
    Pous.P2.Assumptions.P2RingAuditSecure D K R → PousAudited I F i j D K R verdict amount →
      (⟨verdict, fun a => HeldAtLeast F i j (amount a),
        ENNReal.ofReal ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal)⟩ : Narrowing α₀ (Computation L E)).Enforces I

/-- **PoUS enforces the registered inputs held, over a run.** Under P2's security in the ring model at `(D, K, R)`,
where the run's registered inputs are PoUS's audit of the machines at window `(i, j)` (`PousRegisteredAudited`),
the audit enforces `RegisteredHeldAtLeast` at the amount the verifier reads, with PoUS's error `δ + ε_max`, in the
run. -/
def PousRegisteredRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (D K R : ℕ) (verdict : α₀ → Prop) (amount : α₀ → ℕ),
    Pous.P2.Assumptions.P2RingAuditSecure D K R → PousRegisteredAudited I F i j D K R verdict amount →
      (registeredHeld F i j verdict amount (ENNReal.ofReal ((Pous.Params.δ : ℝ) + Pous.Params.εMax.toReal))).Enforces I

end Slowdown.Guarantees
