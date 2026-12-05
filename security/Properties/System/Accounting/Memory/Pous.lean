module

public import Definitions.System.Accounting.Memory.Pous
public import Properties.Pous.PeriodGame
public import Properties.Pous.Pooled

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
* `PousPooledAudited`, `PousPooledRun`: the run is PoUS's audits of the machines over a period of sessions, each
  fixed before its capacity coins, and PoUS enforces the registered inputs held at all but a few windows, with one
  error for the period (`Pous.Period.PooledShortLog`), in place of an error a window.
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

open Verity ResourceAccounting Pous Pous.EndToEnd PousVerifier PousVerifier.Properties Pous.Period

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

/-- **The run is PoUS's audits of the machines over a period of `U` sessions**, at the budget `(D, K, R)` and the
certificate `S`: session `u` audits the registered inputs at the cut that opens window `w u`. Against each program
the run's coins are some `Ω₀` and each session's capacity coins, the ring game's. At every value of them session
`u` is an audited run whose computation, at the session's coins, is the program's circuit; the gates its capacity
account is charged are registered inputs; its device is the window's server and its capacity window the one tick
before the window's cut; its device runs a prover strategy under the device model (`DeviceModel`) and the
instantiation (`Instantiates`), and the certificate fits the state bound (`Fits`); and the verdict holds only
where the verifier's whole decision accepts the session with no break in its data. Each session's joint run, audit
and other coins are fixed before its capacity coins (`Pous.Period.FixedBefore`). No guarantee of an audit's is
part of it. -/
def PousPooledAudited (D K R U : ℕ) (w : Fin U → Fin F.n × Fin F.cuts.J) (S : ℝ) (verdict : α₀ → Prop) : Prop :=
  ∀ P, ∃ (ι α Ω₀ ΩW ΩQ : Type) (_ : Fintype ι) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype Ω₀)
      (_ : Nonempty Ω₀) (d : Fin U → Device ι)
      (au : Ω₀ → (u : Fin U) → (Fin U → (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) →
        Audited L E (d u) α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
      (aud : Ω₀ → Fin U → (Fin U → (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) →
        Audits ΩW ΩQ)
      (o : Ω₀ → Fin U → (Fin U → (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) → ΩW × ΩQ)
      (τ : Ω₀ → Fin U → (Fin U → (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) →
        Strategy ΩW ΩQ)
      (round : ℕ)
      (out : Ω₀ × (Fin U → (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams) → α₀),
    I.AtCoins P out ∧
      (∀ ω₀, FixedBefore (fun u x => (au ω₀ u x).audit) (aud ω₀) (o ω₀)) ∧
      ∀ ω₀ u x,
        I.circuit P (out (ω₀, x)) = (au ω₀ u x).computation .capacity ((o ω₀ u x).1, (o ω₀ u x).2, x u) ∧
        (verdict (out (ω₀, x)) → (aud ω₀ u x).Accepts ((o ω₀ u x).1, (o ω₀ u x).2, x u) ∧
          ¬ (aud ω₀ u x).Break ((o ω₀ u x).1, (o ω₀ u x).2, x u)) ∧
        DeviceModel (au ω₀ u x).audit (aud ω₀ u x) (τ ω₀ u x) D K R round ∧
        Instantiates (aud ω₀ u x) (τ ω₀ u x) ∧
        Fits (d u) ((au ω₀ u x).audit.win .capacity).len round S Pous.EndToEnd.S ∧
        (∀ ω g, (au ω₀ u x).acct ω g = (au ω₀ u x).audit.acct .capacity → g ∈ (au ω₀ u x).registered ω) ∧
        F.server (w u).1 = (au ω₀ u x).chip ∪ (au ω₀ u x).mem ∧
        ∃ c, (au ω₀ u x).audit.win .capacity = ⟨c, 1⟩ ∧ F.cuts.τ (w u).2.castSucc = c + 1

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

/-- **PoUS over a period enforces the registered inputs held at all but a few windows.** Under P2's security in
the ring model at `(D, K, R)`, where the run is PoUS's audits of the machines over a period of `U` sessions
(`PousPooledAudited`) and `M` meets the count at `δ'` (`Pous.Period.CountMeets`), the audits enforce, with the one
error `δ'` for the period, that at each window but those no session audits and `M − 1` more the server holds at
least `⌈S⌉` bits of the registered inputs at the cut that opens it (`RegisteredHeldAtLeastBut`). -/
def PousPooledRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (D K R U M : ℕ) (w : Fin U → Fin F.n × Fin F.cuts.J) (S δ' z : ℝ) (verdict : α₀ → Prop),
    Pous.P2.Assumptions.P2RingAuditSecure D K R → 1 < z → 0 < δ' → Pous.Period.CountMeets U M δ' z →
    PousPooledAudited I F D K R U w S verdict →
      (⟨verdict, fun _ => RegisteredHeldAtLeastBut F ⌈S⌉₊
          ((Finset.univ \ Finset.univ.image w).card + (M - 1)), ENNReal.ofReal δ'⟩ :
        Narrowing α₀ (Computation L E)).Enforces I

end Slowdown.Guarantees
