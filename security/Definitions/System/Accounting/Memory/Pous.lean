module

public import Definitions.System.Accounting.Audit
public import Definitions.Model.Amounts
public import Definitions.Pouw.PerRun

/-!
# PoUS: the bits a server holds (trusted)

The capacity audit (PoUS) establishes the bits held, at a window that is its own. Its window is one tick, and at a
window of the frame whose cut is the end of that tick the server holds at least `⌈S⌉` bits of the declared circuit's
gates (`Audited.held`).

* `MemoryHeld`: it enforces that with the error of its per-run guarantee
  (`ResourceAccounting.Run.CapacitySoundPerRun`). PoUS's period has that guarantee
  (`Properties.Pous.Period.PeriodCapacity`), stated over the verifier's code in the properties tree.
* `MemoryHeldRun`: the same over a run with messages (`Verity.Interaction`), the audit a verdict and an amount read
  off the verifier's output, where the run against each program is an audited run with the audit's per-run
  guarantee (`CapacityAudited`, `AuditOver`).
* `MemoryRegisteredRun`: where the gates the capacity audit charges are registered inputs (`RegisteredAudited`), it
  enforces the bits of the registered inputs held (`registeredHeld`, `RegisteredHeldAtLeast`), which with the
  hardware's memory bound what the server carries outside them (`MemoryAccounted`).

The capacity audit's tick is the one before the cut, so a cut at tick 0 has none: `RegisteredHeldAudited` is
`RegisteredAudited` at a cut a tick comes before, and at tick 0 the premise that the audit enforces the registered
inputs held.
-/

@[expose] public section

namespace Slowdown.Security.Audited

open Verity ResourceAccounting Finset

variable {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] {d : Device ι}
  (au : Audited L E d α ΩW ΩQ ΩS)

/-- **The capacity audit at window `(i, j)`**, at certificate `S` and error `ε`: the window's server holds at least
`⌈S⌉` bits of the declared circuit's gates at the cut that opens the window. -/
def held (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (S ε : ℝ) : Narrowing (ΩW × ΩQ × ΩS) (Computation L E) :=
  au.narrowing .capacity (fun _ => HeldAtLeast F i j ⌈S⌉₊) ε

end Slowdown.Security.Audited

namespace Slowdown.Security

open Verity ResourceAccounting

universe v

variable {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
  (i : Fin F.n) (j : Fin F.cuts.J)

/-- **The run is audited for capacity at window `(i, j)`.** For every program `P` the run against it is an audited
run `au` (its coins the run's, its computation `P`'s circuit), with `MemoryHeld`'s premises on it and the capacity
audit's per-run guarantee at certificate `S` and error `ε`, which accepts wherever the verifier's verdict does and
whose amount `⌈S⌉` is at least the amount the verifier reads. -/
def CapacityAudited (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Fintype ΩS) (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ΩS) (out : ΩW × ΩQ × ΩS → α₀) (res : Resource) (c : ℕ) (S : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .capacity ω) ∧ (∀ ω, amount (out ω) ≤ ⌈S⌉₊) ∧
      au.audit.acct res = au.audit.acct .capacity ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .capacity = ⟨c, 1⟩ ∧ F.cuts.τ j.castSucc = c + 1 ∧ au.audit.CapacitySoundPerRun S ε

/-- **The run's registered inputs are audited for capacity at window `(i, j)`.** As `CapacityAudited`, with the
gates the capacity audit charges registered inputs, whatever account the declared circuit's gates are charged to:
what the audit proves held is the registered inputs. -/
def RegisteredAudited (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  ∀ P, ∃ (ι α ΩW ΩQ ΩS : Type) (_ : Fintype α) (_ : DecidableEq α) (_ : Fintype ΩW) (_ : Fintype ΩQ)
      (_ : Fintype ΩS) (_ : Nonempty ΩW) (_ : Nonempty ΩQ) (_ : Nonempty ΩS) (d : Device ι)
      (au : Audited L E d α ΩW ΩQ ΩS) (out : ΩW × ΩQ × ΩS → α₀) (res : Resource) (c : ℕ) (S : ℝ),
    I.AtCoins P out ∧ (∀ ω, I.circuit P (out ω) = au.computation res ω) ∧
      (∀ ω, verdict (out ω) → au.audit.accepts .capacity ω) ∧ (∀ ω, amount (out ω) ≤ ⌈S⌉₊) ∧
      (∀ ω g, au.acct ω g = au.audit.acct .capacity → g ∈ au.registered ω) ∧ F.server i = au.chip ∪ au.mem ∧
      au.audit.win .capacity = ⟨c, 1⟩ ∧ F.cuts.τ j.castSucc = c + 1 ∧ au.audit.CapacitySoundPerRun S ε

/-- **The capacity audit of the registered inputs at window `(i, j)`'s cut**, with the verdict `verdict` and the
error `error`: the window's server holds at least `amount a` bits of the registered inputs at the cut. -/
def registeredHeld (verdict : α₀ → Prop) (amount : α₀ → ℕ) (error : ENNReal) : Narrowing α₀ (Computation L E) :=
  ⟨verdict, fun a => RegisteredHeldAtLeast F i j (amount a), error⟩

/-- **The registered inputs held are audited at the cut that opens window `(i, j)`.** The capacity audit's tick is
the one before the cut. Where a tick of the run comes before the cut, the run's registered inputs are audited for
capacity there (`RegisteredAudited`). No tick of the run comes before a cut at tick 0, which the cut that opens a
frame's first window is: there the audit is the one that closed the monitoring period before, and that it enforces
the registered inputs held (`registeredHeld`) is the premise. -/
def RegisteredHeldAudited (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ) : Prop :=
  (0 < F.cuts.τ j.castSucc → RegisteredAudited I F i j verdict amount ε) ∧
    (F.cuts.τ j.castSucc = 0 → (registeredHeld F i j verdict amount (ENNReal.ofReal ε)).Enforces I)

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

/-- **The capacity audit enforces the bits held.** The capacity audit's window is the one tick `c`, the cut that
opens window `(i, j)` is the end of that tick on the device `chip ∪ mem`, and the declared circuit's gates are those
of an account `res` the capacity audit charges. Where the capacity audit has its per-run guarantee at certificate `S`
and error `ε`, it enforces `HeldAtLeast` at `⌈S⌉` with error `ε`, at the run of the audits' coins. -/
def MemoryHeld : Prop :=
  ∀ {L : Type*} {E ι α ΩW ΩQ ΩS : Type} [Fintype α] [DecidableEq α] [DecidableEq L] [Fintype ΩW] [Fintype ΩQ]
    [Fintype ΩS] [Nonempty ΩW] [Nonempty ΩQ] [Nonempty ΩS] {d : Device ι} (au : Audited L E d α ΩW ΩQ ΩS)
    (F : Frame L) (i : Fin F.n) (j : Fin F.cuts.J) (res : Resource) (c : ℕ) (S ε : ℝ),
    au.audit.acct res = au.audit.acct .capacity → F.server i = au.chip ∪ au.mem →
    au.audit.win .capacity = ⟨c, 1⟩ → F.cuts.τ j.castSucc = c + 1 → au.audit.CapacitySoundPerRun S ε →
    (au.held F i j S ε).Enforces (au.interaction res)

/-- **The capacity audit enforces the bits held, over a run.** At the verifier's output `a` the audit of window
`(i, j)` has the verdict `verdict a` and reads the amount `amount a`. Where the run is audited for capacity at the
window (`CapacityAudited`), the audit enforces `HeldAtLeast` at the amount the verifier reads, with error `ε`, in
the run. -/
def MemoryHeldRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ),
    CapacityAudited I F i j verdict amount ε →
      (⟨verdict, fun a => HeldAtLeast F i j (amount a), ENNReal.ofReal ε⟩ :
        Narrowing α₀ (Computation L E)).Enforces I

/-- **The capacity audit enforces the registered inputs held, over a run.** Where the run's registered inputs are
audited for capacity at the window (`RegisteredAudited`), the audit enforces `RegisteredHeldAtLeast` at the amount
the verifier reads, with error `ε`, in the run, whatever the declared circuit's gates are. -/
def MemoryRegisteredRun : Prop :=
  ∀ {L : Type*} {E α₀ : Type} [DecidableEq L] (I : Interaction.{_, v} α₀ (Computation L E)) (F : Frame L)
    (i : Fin F.n) (j : Fin F.cuts.J) (verdict : α₀ → Prop) (amount : α₀ → ℕ) (ε : ℝ),
    RegisteredAudited I F i j verdict amount ε →
      (registeredHeld F i j verdict amount (ENNReal.ofReal ε)).Enforces I

end Slowdown.Guarantees
